#!/usr/bin/env python3
"""sweep_C_leverage.py -- Direction-C (event-triggered CP) GPU probe, LOCKED design.
Uploaded and py_compile-verified on the cluster at ./sweep_C_leverage.py.

ONE row per scene. Per scene, with the SAME frozen model:
  (1) FULL    : native multi-agent fusion, no bandwidth degradation.
  (2) EGO-ONLY: genuine single-agent perception via a FUSION-LEVEL slice to the ego
                token (record_len=1, ego affine = identity). NOT collaborator-rho->0.
  (3) STARVE  : collaborator-rho~0 NEGATIVE CONTROL (bias quantifier, never headline).
  (4) EGO-JITTER seeds: EGO-ONLY re-scored with small score tie-break perturbations to
                test flip-stability of the leverage label (low-denominator artifact control).

LEVERAGE TARGET = nf_recall_le20 @ IoU 0.7. PRIMARY = COUNT leverage
L_count = matched_FULL_le20 - matched_EGO_le20 (integer). RATIO logged too.
Ego-observable features from the EGO-ONLY forward ONLY. GT keys live in a gt__ namespace
and are NEVER predictor inputs.

Backbones: v2xvit (V2XViTFusion.forward) | w2c (Where2comm.forward; psm_single=ego conf).
Output: ./results_out/scoutC_<backbone>_<tag>_seed<seed>/task_XXX.jsonl
"""
import argparse, json, math, pickle, time, sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, ".")

_MODE = "full"            # "full" | "ego" | "starve"
_LAST_EGO_PSM = None
_LAST_RL = None           # actual fused agent count (record_len) of the last forward
_STARVE_RHO = 1e-3

import bw_simulator
bw_simulator.DISABLE_AWGN = True   # deterministic passthrough on both backbones


def set_mode(m):
    global _MODE
    assert m in ("full", "ego", "starve")
    _MODE = m


# ---------- V2X-ViT STTF guard: handle ego-only (L=1) gracefully ----------
# STTF.forward warps collaborators x[:,1:] to ego; at L=1 that slice is EMPTY ->
# affine_grid([0,...]) crash. At L=1 there is nothing to warp, so STTF is identity
# (return ego). L>=2 delegates to the ORIGINAL (bit-identical for full/starve).
_sttf_orig = None

def install_sttf_guard():
    global _sttf_orig
    from opencood.models.sub_modules.v2xvit_basic import STTF
    if _sttf_orig is None:
        _sttf_orig = STTF.forward

    def patched(self, x, mask, spatial_correction_matrix):
        # x: (B, L, H, W, C); original permutes to (B,L,C,H,W) internally
        L = x.shape[1]
        if L == 1:
            return x  # single ego token: no collaborator compensation, identity
        return _sttf_orig(self, x, mask, spatial_correction_matrix)

    STTF.forward = patched


# ---------- V2X-ViT fusion patch ----------
_v2xvit_orig = None

def install_v2xvit_patch():
    global _v2xvit_orig
    from opencood.models.fuse_modules.fusion_in_one import V2XViTFusion
    if _v2xvit_orig is None:
        _v2xvit_orig = V2XViTFusion.forward

    def patched(self, x, record_len, normalized_affine_matrix):
        if _MODE == "full":
            return _v2xvit_orig(self, x, record_len, normalized_affine_matrix)
        if _MODE == "ego":
            new_x, offset = [], 0
            for n in record_len:
                n = int(n)
                new_x.append(x[offset:offset + 1])     # ego row only
                offset += n
            x1 = torch.cat(new_x, dim=0)
            rl1 = torch.ones_like(record_len)
            aff1 = normalized_affine_matrix[:, :1, :1]  # (B,1,1,2,3) ego->ego
            return _v2xvit_orig(self, x1, rl1, aff1)
        # starve: zero out collaborator tokens (NEGATIVE CONTROL only)
        new_x, offset = [], 0
        for n in record_len:
            n = int(n)
            xs = x[offset:offset + n].clone()
            if n > 1:
                xs[1:] = xs[1:] * _STARVE_RHO
            new_x.append(xs)
            offset += n
        xz = torch.cat(new_x, dim=0)
        return _v2xvit_orig(self, xz, record_len, normalized_affine_matrix)

    V2XViTFusion.forward = patched


# ---------- Where2comm fusion patch ----------
_w2c_orig = None

def install_w2c_patch():
    global _w2c_orig
    from opencood.models.fuse_modules.where2comm_fuse import Where2comm
    if _w2c_orig is None:
        _w2c_orig = Where2comm.forward

    def patched(self, x, psm_single, record_len, pairwise_t_matrix, backbone=None):
        global _LAST_EGO_PSM
        try:
            off, egos = 0, []
            for n in record_len:
                n = int(n)
                egos.append(psm_single[off:off + 1])
                off += n
            _LAST_EGO_PSM = torch.cat(egos, dim=0).detach()
        except Exception:
            _LAST_EGO_PSM = None
        if _MODE == "full":
            return _w2c_orig(self, x, psm_single, record_len, pairwise_t_matrix, backbone=backbone)
        if _MODE == "ego":
            new_x, new_p, off = [], [], 0
            for n in record_len:
                n = int(n)
                new_x.append(x[off:off + 1]); new_p.append(psm_single[off:off + 1])
                off += n
            x1 = torch.cat(new_x, dim=0); p1 = torch.cat(new_p, dim=0)
            rl1 = torch.ones_like(record_len)
            t1 = pairwise_t_matrix[:, :1, :1]
            return _w2c_orig(self, x1, p1, rl1, t1, backbone=backbone)
        new_x, off = [], 0
        for n in record_len:
            n = int(n)
            xs = x[off:off + n].clone()
            if n > 1:
                xs[1:] = xs[1:] * _STARVE_RHO
            new_x.append(xs); off += n
        xz = torch.cat(new_x, dim=0)
        return _w2c_orig(self, xz, psm_single, record_len, pairwise_t_matrix, backbone=backbone)

    Where2comm.forward = patched


def matched_nearfield(det_boxes, det_score, gt_boxes, iou_thresh, score_jitter=0.0, rng=None):
    """Greedy-by-confidence matching; returns integer matched COUNTS + denominators.
    score_jitter>0 perturbs det scores BEFORE ordering (flip-stability control)."""
    from opencood.utils import common_utils
    out = {"n_gt": 0, "recall_all": float("nan"),
           "n_le20": 0, "matched_le20": 0, "recall_le20": float("nan"),
           "n_le30": 0, "matched_le30": 0, "recall_le30": float("nan")}
    if gt_boxes is None or len(gt_boxes) == 0:
        return out
    gt_np = common_utils.torch_tensor_to_numpy(gt_boxes)
    n_gt = gt_np.shape[0]; last = gt_np.shape[-1]
    centers = gt_np.reshape(n_gt, -1, last).mean(axis=1)
    dist = np.linalg.norm(centers[:, :2], axis=1)
    matched = np.zeros(n_gt, dtype=bool)
    if det_boxes is not None and len(det_boxes) > 0:
        det_np = common_utils.torch_tensor_to_numpy(det_boxes)
        score_np = common_utils.torch_tensor_to_numpy(det_score).astype(np.float64)
        if score_jitter > 0 and rng is not None:
            score_np = score_np + rng.uniform(-score_jitter, score_jitter, size=score_np.shape)
        order = np.argsort(-score_np)
        det_polys = list(common_utils.convert_format(det_np))
        gt_polys = list(common_utils.convert_format(gt_np))
        avail = list(range(n_gt))
        for i in order:
            if not avail:
                break
            ious = np.asarray(common_utils.compute_iou(det_polys[int(i)],
                                                       [gt_polys[j] for j in avail]))
            if ious.size == 0 or np.max(ious) < iou_thresh:
                continue
            matched[avail.pop(int(np.argmax(ious)))] = True
    out["n_gt"] = int(n_gt); out["recall_all"] = float(matched.mean())
    for rm, key in ((20.0, "le20"), (30.0, "le30")):
        m = dist <= rm
        out[f"n_{key}"] = int(m.sum())
        out[f"matched_{key}"] = int(matched[m].sum())
        out[f"recall_{key}"] = float(matched[m].mean()) if m.sum() > 0 else float("nan")
    return out


def ego_features(det_boxes, det_score, ego_psm_map, lidar_range, gate=0.30):
    """Ego-observable features (pre-cooperation). NO GT."""
    from opencood.utils import common_utils
    f = {}
    if det_boxes is not None and len(det_boxes) > 0:
        db = common_utils.torch_tensor_to_numpy(det_boxes)
        sc = common_utils.torch_tensor_to_numpy(det_score).astype(np.float64)
        last = db.shape[-1]
        ctr = db.reshape(db.shape[0], -1, last).mean(axis=1)
        d = np.linalg.norm(ctr[:, :2], axis=1); nf = d <= 20.0
        f["ego_det_count"] = int(len(sc)); f["ego_nf_det_count"] = int(nf.sum())
        f["ego_nf_det_count_le30"] = int((d <= 30.0).sum())
        f["ego_score_mean"] = float(sc.mean()); f["ego_score_max"] = float(sc.max())
        f["ego_score_p10"] = float(np.percentile(sc, 10))
        f["ego_nf_mean_score"] = float(sc[nf].mean()) if nf.any() else 0.0
        f["ego_frac_low_conf"] = float((sc < 0.30).mean())
        f["ego_nearest_det_dist"] = float(d.min())
        p = sc / (sc.sum() + 1e-9)
        f["ego_score_entropy"] = float(-(p * np.log(p + 1e-12)).sum())
        f["ego_has_any_det"] = 1
    else:
        for k in ["ego_det_count", "ego_nf_det_count", "ego_nf_det_count_le30",
                  "ego_score_mean", "ego_score_max", "ego_score_p10",
                  "ego_nf_mean_score", "ego_frac_low_conf", "ego_score_entropy"]:
            f[k] = 0.0
        f["ego_nearest_det_dist"] = 1e3; f["ego_has_any_det"] = 0
    if ego_psm_map is not None:
        m = torch.sigmoid(ego_psm_map.float())
        m = m.amax(dim=1, keepdim=True) if m.dim() == 4 else m
        m = m[0, 0].cpu().numpy(); H, W = m.shape
        f["ego_psm_conf_mean"] = float(m.mean()); f["ego_psm_conf_max"] = float(m.max())
        pm = m.flatten() / (m.sum() + 1e-9)
        f["ego_psm_entropy"] = float(-(pm * np.log(pm + 1e-12)).sum())
        f["ego_occupancy_frac"] = float((m > gate).mean())
        xmin, ymin, xmax, ymax = lidar_range[0], lidar_range[1], lidar_range[3], lidar_range[4]
        ys = ymin + (np.arange(H) + 0.5) * (ymax - ymin) / H
        xs = xmin + (np.arange(W) + 0.5) * (xmax - xmin) / W
        XX, YY = np.meshgrid(xs, ys)
        nfmask = np.sqrt(XX ** 2 + YY ** 2) <= 20.0
        f["ego_psm_nf_mass"] = float(m[nfmask].sum())
        f["ego_psm_nf_occ_frac"] = float((m[nfmask] > gate).mean()) if nfmask.any() else 0.0
        f["ego_psm_nf_mean"] = float(m[nfmask].mean()) if nfmask.any() else 0.0
    else:
        for k in ["ego_psm_conf_mean", "ego_psm_conf_max", "ego_psm_entropy",
                  "ego_occupancy_frac", "ego_psm_nf_mass", "ego_psm_nf_occ_frac",
                  "ego_psm_nf_mean"]:
            f[k] = float("nan")
    return f


def to_dev(d, device):
    if isinstance(d, torch.Tensor): return d.to(device)
    if isinstance(d, dict): return {k: to_dev(v, device) for k, v in d.items()}
    if isinstance(d, list): return [to_dev(v, device) for v in d]
    return d


def build_v2xvit(model_dir, val_pkl, device):
    sys.path.insert(0, "/path/to/CoAlign")
    import argparse as ap
    import opencood.hypes_yaml.yaml_utils as yaml_utils
    from opencood.tools import train_utils
    from opencood.data_utils.datasets import build_dataset
    opt = ap.Namespace(model_dir=model_dir, fusion_method="intermediate",
                       save_npy=False, no_score=False, note="", save_vis_interval=0)
    hypes = yaml_utils.load_yaml(None, opt)
    if hypes.get("noise_setting", {}).get("add_noise"):
        hypes["noise_setting"]["add_noise"] = False
    hypes["root_dir"] = val_pkl; hypes["validate_dir"] = val_pkl
    model = train_utils.create_model(hypes)
    bestval = sorted(Path(model_dir).glob("net_epoch_bestval_at*.pth"))[-1]
    state = torch.load(str(bestval), map_location="cpu", weights_only=False)
    model.load_state_dict(state, strict=False)
    model = model.to(device).eval()
    install_v2xvit_patch()
    install_sttf_guard()   # let ego-only (L=1) pass through STTF without the empty-collaborator crash
    dataset = build_dataset(hypes, visualize=False, train=False)
    aa = hypes.get("postprocess", {}).get("anchor_args", {})
    lidar_range = aa["cav_lidar_range"] if "cav_lidar_range" in aa \
        else hypes["preprocess"]["cav_lidar_range"]
    return model, dataset, list(map(float, lidar_range))


def build_w2c(checkpoint, config, data_dir, device):
    sys.path.insert(0, "/path/to/OpenCOOD")
    import yaml
    from opencood.models.point_pillar_where2comm import PointPillarWhere2comm
    from opencood.data_utils.datasets.intermediate_fusion_dataset import IntermediateFusionDataset
    with open(config) as fh:
        cfg = yaml.unsafe_load(fh)
    cfg["root_dir"] = data_dir; cfg["validate_dir"] = data_dir
    if cfg.get("noise_setting", {}).get("add_noise"):
        cfg["noise_setting"]["add_noise"] = False
    vs = np.array(cfg["preprocess"]["args"]["voxel_size"])
    lr = np.array(cfg["model"]["args"]["lidar_range"])
    gs = np.round((lr[3:] - lr[:3]) / vs).astype(int)
    cfg["model"]["args"]["point_pillar_scatter"]["grid_size"] = gs.tolist()
    cfg["postprocess"]["anchor_args"]["W"] = int(gs[0]); cfg["postprocess"]["anchor_args"]["H"] = int(gs[1])
    cfg["postprocess"]["anchor_args"]["feature_stride"] = 4
    cfg["postprocess"]["anchor_args"]["vh"] = float(vs[1]); cfg["postprocess"]["anchor_args"]["vw"] = float(vs[0])
    w2c = PointPillarWhere2comm(cfg["model"]["args"])
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    w2c.load_state_dict(state, strict=False)
    w2c = w2c.to(device).eval()
    install_w2c_patch()
    dataset = IntermediateFusionDataset(params=cfg, visualize=False, train=False)
    return w2c, dataset, list(map(float, lr))


def scenario_id_v2xvit(val_entry):
    try:
        import os
        base = os.path.basename(val_entry["lidar_path_1"])
        return f"scene_{base.split('_')[1]}"
    except Exception:
        return "scene_unknown"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--backbone", choices=["v2xvit", "w2c"], required=True)
    p.add_argument("--model_dir",
                   default="/path/to/CoAlign/opencood/logs/v2xsim_point_pillar_lidar_v2xvit_withnoise_2026_06_18_00_47_17")
    p.add_argument("--val_pkl",
                   default="/path/to/CoAlign/dataset/v2xsim2_info/v2xsim_infos_val.pkl")
    p.add_argument("--checkpoint", default="/path/to/checkpoints/where2comm_epoch29/net_epoch29.pth")
    p.add_argument("--config", default="/path/to/OpenCOOD/opencood/hypes_yaml/point_pillar_where2comm.yaml")
    p.add_argument("--data_dir", default="/path/to/data/opv2v/validate")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--tag", default="primary")
    p.add_argument("--task_id", type=int, default=0)
    p.add_argument("--num_tasks", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n_jitter", type=int, default=3)
    p.add_argument("--jitter_eps", type=float, default=0.02)
    p.add_argument("--max_scenes", type=int, default=0)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"task_{args.task_id:03d}_of_{args.num_tasks:03d}.jsonl"

    if args.backbone == "v2xvit":
        model, dataset, lidar_range = build_v2xvit(args.model_dir, args.val_pkl, device)
        with open(args.val_pkl, "rb") as fh:
            val = pickle.load(fh)
        n_total = len(dataset)
        def get_meta(sc):
            e = val[int(sc)]; return int(e["agent_num"]), scenario_id_v2xvit(e)
        bb, ds = "v2xvit", "v2xsim"
    else:
        model, dataset, lidar_range = build_w2c(args.checkpoint, args.config, args.data_dir, device)
        n_total = len(dataset)
        def get_meta(sc):
            return None, f"opv2v_scene_{int(sc) // 100}"
        bb, ds = "where2comm", "opv2v"; val = None

    all_idx = list(range(n_total))
    if args.max_scenes > 0:
        all_idx = all_idx[:args.max_scenes]
    my_idx = all_idx[args.task_id::args.num_tasks]
    print(f"[setup] backbone={bb} dataset={ds} total={n_total} mine={len(my_idx)} "
          f"lidar_range={lidar_range}", flush=True)

    def forward_scene(sc):
        global _LAST_RL
        sample = dataset[int(sc)]
        batch = dataset.collate_batch_test([sample])
        batch = to_dev(batch, device)
        try:
            _LAST_RL = int(batch["ego"]["record_len"].sum().item())
        except Exception:
            _LAST_RL = None
        with torch.no_grad():
            out = model(batch["ego"])
        pred_box, pred_score, gt_box = dataset.post_process(batch, {"ego": out})
        psm = out.get("cls_preds") if isinstance(out, dict) else None
        ego_map = None
        if args.backbone == "w2c" and _LAST_EGO_PSM is not None:
            ego_map = _LAST_EGO_PSM[:1]
        elif psm is not None:
            ego_map = psm[:1]
        return pred_box, pred_score, gt_box, ego_map

    if args.smoke:
        print("[smoke] validating record_len=1 ego-only baseline on 30 scenes", flush=True)
        viol_runerr = viol_ego_gt_full = viol_not_invariant = n_chk = 0
        for sc in my_idx[:30]:
            try:
                set_mode("full"); fb, fs, fg, _ = forward_scene(sc)
                rf = matched_nearfield(fb, fs, fg, 0.7)
                set_mode("ego"); eb, es, eg, _ = forward_scene(sc)
                re = matched_nearfield(eb, es, eg, 0.7)
                set_mode("starve"); _ = forward_scene(sc)
                set_mode("ego"); eb2, es2, eg2, _ = forward_scene(sc)
                re2 = matched_nearfield(eb2, es2, eg2, 0.7)
                n_chk += 1
                if not (np.isnan(re["recall_all"]) or np.isnan(rf["recall_all"])):
                    if re["recall_all"] > rf["recall_all"] + 1e-6:
                        viol_ego_gt_full += 1
                if re["matched_le20"] != re2["matched_le20"]:
                    viol_not_invariant += 1
            except Exception as e:
                viol_runerr += 1
                print(f"[smoke][err] scene {sc}: {type(e).__name__}: {e}", flush=True)
        print(f"[smoke] checked={n_chk} run_errors={viol_runerr} "
              f"ego_recall>full={viol_ego_gt_full}/{n_chk} "
              f"ego_not_invariant={viol_not_invariant}/{n_chk}", flush=True)
        ok = (viol_runerr == 0 and (n_chk > 0 and viol_ego_gt_full <= 0.10 * n_chk)
              and viol_not_invariant == 0)
        print(f"[smoke] BASELINE_VALID={ok}", flush=True)
        return

    rows = []; t0 = time.time()
    for k, sc in enumerate(my_idx):
        agent_num, scen = get_meta(sc)
        row = {"scene_idx": int(sc), "backbone": bb, "dataset": ds, "seed": args.seed,
               "tag": args.tag, "scenario": scen, "_shard": args.task_id}
        try:
            set_mode("full"); fb, fs, fg, _ = forward_scene(sc)
            row["record_len_actual"] = _LAST_RL   # actual fused agent count (diagnostic; nominal sparsity = agent_num)
            rf = matched_nearfield(fb, fs, fg, 0.7); rf50 = matched_nearfield(fb, fs, fg, 0.5)
            set_mode("ego"); eb, es, eg, ego_map = forward_scene(sc)
            re = matched_nearfield(eb, es, eg, 0.7); re50 = matched_nearfield(eb, es, eg, 0.5)
            feats = ego_features(eb, es, ego_map, lidar_range)
            set_mode("starve"); sbx, ssx, sgx, _ = forward_scene(sc)
            rs = matched_nearfield(sbx, ssx, sgx, 0.7)
            if agent_num is None:
                try:
                    b = dataset.collate_batch_test([dataset[int(sc)]])
                    agent_num = int(b["ego"]["record_len"][0])
                except Exception:
                    agent_num = -1
            row["agent_num"] = int(agent_num)
            row["gt__n_le20"] = int(rf["n_le20"]); row["gt__n_le30"] = int(rf["n_le30"]); row["gt__n_gt"] = int(rf["n_gt"])
            row["L_count_70"] = int(rf["matched_le20"] - re["matched_le20"])
            row["L_ratio_70"] = (float(rf["recall_le20"] - re["recall_le20"]) if (rf["n_le20"] > 0) else float("nan"))
            row["L_count_50"] = int(rf50["matched_le20"] - re50["matched_le20"])
            row["L_ratio_50"] = (float(rf50["recall_le20"] - re50["recall_le20"]) if (rf50["n_le20"] > 0) else float("nan"))
            row["nf_recall_le20_70_FULL"] = rf["recall_le20"]; row["nf_recall_le20_70_EGO"] = re["recall_le20"]
            row["matched_le20_70_FULL"] = int(rf["matched_le20"]); row["matched_le20_70_EGO"] = int(re["matched_le20"])
            row["recall_all_70_FULL"] = rf["recall_all"]; row["recall_all_70_EGO"] = re["recall_all"]
            row["genuine_need"] = int(rf["matched_le20"] > re["matched_le20"])
            row["L_count_70_STARVE"] = int(rs["matched_le20"] - re["matched_le20"])
            stable_ge1, stable_ge2 = 1, 1
            for js in range(args.n_jitter):
                rj = np.random.default_rng(1000 + js)
                rej = matched_nearfield(eb, es, eg, 0.7, score_jitter=args.jitter_eps, rng=rj)
                lcj = rf["matched_le20"] - rej["matched_le20"]
                if (lcj >= 1) != (row["L_count_70"] >= 1): stable_ge1 = 0
                if (lcj >= 2) != (row["L_count_70"] >= 2): stable_ge2 = 0
            row["L_ge1_stable"] = stable_ge1; row["L_ge2_stable"] = stable_ge2
            for kk, vv in feats.items():
                row["feat__" + kk] = vv
            if args.backbone == "v2xvit":
                try:
                    e = val[int(sc)]; ep = np.asarray(e["lidar_pose_1"])[:2, 3]; dmin = 1e3
                    for cav in (2, 3, 4, 5):
                        kp = f"lidar_pose_{cav}"
                        if kp in e and e[kp] is not None:
                            cp = np.asarray(e[kp])[:2, 3]; dmin = min(dmin, float(np.linalg.norm(cp - ep)))
                    row["feat__nearest_collab_dist"] = dmin
                except Exception:
                    row["feat__nearest_collab_dist"] = float("nan")
        except Exception as e:
            row["error"] = f"{type(e).__name__}: {e}"
            print(f"[warn] scene {sc}: {row['error']}", flush=True)
        rows.append(row)
        if (k + 1) % 50 == 0:
            el = time.time() - t0; r = (k + 1) / max(el, 1e-6)
            print(f"[progress] {k+1}/{len(my_idx)} {r:.2f} scene/s "
                  f"ETA {(len(my_idx)-k-1)/max(r,1e-6)/60:.1f} min", flush=True)
            with out_path.open("w") as fh:
                for rr in rows: fh.write(json.dumps(rr) + "\n")
    with out_path.open("w") as fh:
        for rr in rows: fh.write(json.dumps(rr) + "\n")
    print(f"[done] {len(rows)} rows in {(time.time()-t0)/60:.1f} min -> {out_path}", flush=True)


if __name__ == "__main__":
    main()