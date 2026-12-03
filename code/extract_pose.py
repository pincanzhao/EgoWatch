#!/usr/bin/env python3
"""E4 — REAL SE(2) POSE fault (not a feature roll). Inject a deterministic localization error into ONE
agent's lidar_pose (x,y,yaw) via add_noise_data_dict; the dataset projects that agent's lidar to ego space
with the WRONG pose -> its feature is mis-registered -> its solo detections are displaced in the ego frame.
Tests whether the SAME training-free cross-consensus localizer catches the CANONICAL pose fault (what
RoCo/CoAlign target), including a faulty EGO. Localizer code is UNCHANGED from the feature-shift version;
only the corruption mechanism differs -> kills the "four fault names = one torch.roll" critique.
SANITY: pose error must DROP fused AP (else injection is wrong). HEADLINE: localization hit (incl ego) high.
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, ".")
import sweep_C_leverage as S
import extract_xagree as X

_KEEP = None; _DROP = None; _POSE_IDX = None; _POSE_SEED = 0; _POS_STD = 3.0; _ROT_STD = 5.0


def _patched_add_noise(data_dict, noise_setting):
    """perturb ONLY the cav at ordered position _POSE_IDX with a deterministic SE(2) pose error."""
    items = list(data_dict.items())
    for cav_id, content in items:
        content['params']['lidar_pose_clean'] = content['params']['lidar_pose']
    if _POSE_IDX is not None and _POSE_IDX < len(items):
        rng = np.random.default_rng(int(_POSE_SEED) * 1000 + int(_POSE_IDX))
        xy = rng.normal(0, _POS_STD, size=2); yaw = rng.normal(0, _ROT_STD)
        noise = np.array([xy[0], xy[1], 0.0, 0.0, yaw, 0.0])      # [x,y,z,roll,yaw,pitch]
        _, content = items[_POSE_IDX]
        content['params']['lidar_pose'] = list(np.asarray(content['params']['lidar_pose'], float) + noise)
    return data_dict


def _keep_only(x, record_len):
    new_x, off, rl = [], 0, []
    for n in record_len:
        n = int(n); new_x.append(x[off + _KEEP:off + _KEEP + 1]); rl.append(1); off += n
    return torch.cat(new_x, 0), torch.tensor(rl, device=record_len.device, dtype=record_len.dtype)


def _drop(x, record_len, drop):
    new_x, keep, off, rl = [], [], 0, []
    for n in record_len:
        n = int(n); idxs = [i for i in range(n) if i != drop]
        for i in idxs: new_x.append(x[off + i:off + i + 1])
        keep.append(idxs); rl.append(len(idxs)); off += n
    return torch.cat(new_x, 0), torch.tensor(rl, device=record_len.device, dtype=record_len.dtype), keep


def install_v2xvit():
    from opencood.models.fuse_modules.fusion_in_one import V2XViTFusion
    ov = V2XViTFusion.forward
    def patched(self, x, record_len, aff):
        if _KEEP is not None:
            x2, rl2 = _keep_only(x, record_len); B = aff.shape[0]
            a2 = torch.stack([aff[b, _KEEP, _KEEP] for b in range(B)]).view(B, 1, 1, *aff.shape[3:])
            return ov(self, x2, rl2, a2)
        if _DROP is None: return ov(self, x, record_len, aff)
        x2, rl2, keep = _drop(x, record_len, _DROP); Lp = int(rl2.max()); B = aff.shape[0]
        a2 = torch.zeros((B, Lp, Lp) + tuple(aff.shape[3:]), device=aff.device, dtype=aff.dtype)
        for b in range(B):
            for a, ia in enumerate(keep[b]):
                for c, ic in enumerate(keep[b]): a2[b, a, c] = aff[b, ia, ic]
        return ov(self, x2, rl2, a2)
    V2XViTFusion.forward = patched


def uncorrob_frac(Dk, others):
    if Dk is None or len(Dk) == 0: return 0.0
    allb = [b for b in others if b is not None and len(b) > 0]
    if not allb: return 1.0
    cat = torch.cat(allb, 0); m, _ = X.match_a_to_b(Dk, cat, 0.5)
    return float((~m).mean())


def ap_of(pb, ps, gb, eu, iou=0.7):
    if pb is None or gb is None or len(pb) == 0 or len(gb) == 0: return float("nan")
    r = {iou: {"tp": [], "fp": [], "gt": 0, "score": []}}; eu.caluclate_tp_fp(pb, ps, gb, r, iou)
    try: ap, _, _ = eu.calculate_ap(r, iou)
    except TypeError: ap, _, _ = eu.calculate_ap(r, iou, False)
    return float(ap)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--task_id", type=int, default=0); ap.add_argument("--num_tasks", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--pos_std", type=float, default=3.0); ap.add_argument("--rot_std", type=float, default=5.0)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--model_dir", default="/path/to/CoAlign/opencood/logs/v2xsim_point_pillar_lidar_v2xvit_withnoise_2026_06_18_00_47_17")
    ap.add_argument("--val_pkl", default="/path/to/CoAlign/dataset/v2xsim2_info/v2xsim_infos_val.pkl")
    args = ap.parse_args()
    global _KEEP, _DROP, _POSE_IDX, _POSE_SEED, _POS_STD, _ROT_STD
    _POS_STD, _ROT_STD = args.pos_std, args.rot_std
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"task_{args.task_id:03d}_of_{args.num_tasks:03d}.jsonl"
    model, dataset, _ = S.build_v2xvit(args.model_dir, args.val_pkl, device); install_v2xvit()
    # monkeypatch the per-agent pose noise everywhere it's imported
    import opencood.utils.pose_utils as PU
    PU.add_noise_data_dict = _patched_add_noise
    for mn, mod in list(sys.modules.items()):
        if mod is not None and getattr(mod, "add_noise_data_dict", None) is not None and "pose_utils" not in mn:
            try: mod.add_noise_data_dict = _patched_add_noise
            except Exception: pass
    import pickle; val = pickle.load(open(args.val_pkl, "rb"))
    meta = lambda sc: S.scenario_id_v2xvit(val[int(sc)])
    from opencood.utils import eval_utils
    idx = list(range(len(dataset)))[args.task_id::args.num_tasks]
    if args.smoke: idx = idx[:200]
    rng = np.random.default_rng(args.seed)
    print(f"[setup] v2xvit POSE fault pos_std={_POS_STD} rot_std={_ROT_STD} mine={len(idx)}", flush=True)

    def run(sc, keep=None, drop=None, pose_idx=None):
        global _KEEP, _DROP, _POSE_IDX, _POSE_SEED
        _KEEP, _DROP, _POSE_IDX, _POSE_SEED = keep, drop, pose_idx, int(sc)
        b = S.to_dev(dataset.collate_batch_test([dataset[int(sc)]]), device)
        with torch.no_grad(): out = model(b["ego"])
        pb, ps, gb = dataset.post_process(b, {"ego": out})
        rl = int(b["ego"]["record_len"].sum().item())
        return pb, ps, gb, rl

    rows = []; t0 = time.time()
    for kk, sc in enumerate(idx):
        try:
            pb0, ps0, gb, rl = run(sc)                                  # clean (no pose fault)
            if rl < 3 or pb0 is None or len(pb0) == 0: continue
            f = int(rng.integers(0, rl))                               # faulty agent (incl ego=0)
            ap_clean = ap_of(pb0, ps0, gb, eval_utils)
            pbc, psc, _, _ = run(sc, pose_idx=f); ap_corrupt = ap_of(pbc, psc, gb, eval_utils)  # SANITY
            Dalone = [run(sc, keep=k, pose_idx=f)[0] for k in range(rl)]
            anomaly = {k: uncorrob_frac(Dalone[k], [Dalone[m] for m in range(rl) if m != k]) for k in range(rl)}
            kbest = max(anomaly, key=anomaly.get); hit = int(kbest == f)
            # AP recovery by dropping predicted (mitigation)
            apdrop = ap_of(*run(sc, drop=kbest, pose_idx=f)[:3], eval_utils)
            rows.append({"scene": int(sc), "scenario": meta(sc), "rl": rl, "f": f, "ego_corrupted": int(f == 0),
                         "ap_clean": ap_clean, "ap_corrupt": ap_corrupt, "ap_drop_pred": apdrop,
                         "hit_top1": hit, "anomaly_f": float(anomaly[f]),
                         "anomaly_clean_max": float(max([anomaly[k] for k in range(rl) if k != f], default=0.0))})
        except Exception as e:
            print(f"[warn] {sc}: {type(e).__name__}: {e}", flush=True)
        if (kk + 1) % 25 == 0:
            print(f"[progress] {kk+1}/{len(idx)} rows={len(rows)} {(time.time()-t0)/60:.1f}min", flush=True)
            with out_path.open("w") as g:
                for r in rows: g.write(json.dumps(r) + "\n")
    with out_path.open("w") as g:
        for r in rows: g.write(json.dumps(r) + "\n")
    print(f"[done] {len(rows)} -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
