#!/usr/bin/env python3
"""CAMERA-READY E-SE2 — detection and REPAIR under real SE(2) ego pose faults (R2 commitment).

Injects a deterministic SE(2) pose error (x, y, yaw) into the EGO's lidar_pose via the
add_noise_data_dict hook (same mechanism as extract_pose.py), then compares three repairs:
  fixA  phase-correlation translation de-shift of the ego feature (ours, Eq 11; no yaw term)
  fixB  CoAlign-style box matching: match the ego's solo boxes to the peers' consensus boxes,
        estimate a rigid SE(2) transform (Umeyama), and correct the ego pose (reference)
  oracle = ap_clean (perfect pose correction).
Also records the agreement scores so SE(2) detection AUROC can be computed against the
existing clean calibration runs. Sign convention of fixB is self-calibrated on the first
scenes against the KNOWN injected noise (prints the choice; not fitted to AP).
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, ".")
import sweep_C_leverage as S
import extract_xagree as X

_KEEP = None; _DROP = None; _POSE_IDX = None; _POSE_SEED = 0; _POS_STD = 3.0; _ROT_STD = 5.0
_POSE_CORR = None            # (dx, dy, dyaw) added on top of the injected noise (repair B)
_DESHIFT = {}                # feature roll applied inside the fusion (repair A)
_CAPTURE = False; _CAP = {}


def _patched_add_noise(data_dict, noise_setting):
    items = list(data_dict.items())
    for cav_id, content in items:
        content['params']['lidar_pose_clean'] = content['params']['lidar_pose']
    if _POSE_IDX is not None and _POSE_IDX < len(items):
        rng = np.random.default_rng(int(_POSE_SEED) * 1000 + int(_POSE_IDX))
        xy = rng.normal(0, _POS_STD, size=2); yaw = rng.normal(0, _ROT_STD)
        noise = np.array([xy[0], xy[1], 0.0, 0.0, yaw, 0.0])      # [x,y,z,roll,yaw,pitch]
        if _POSE_CORR is not None:
            noise = noise + np.array([_POSE_CORR[0], _POSE_CORR[1], 0.0, 0.0, _POSE_CORR[2], 0.0])
        _, content = items[_POSE_IDX]
        content['params']['lidar_pose'] = list(np.asarray(content['params']['lidar_pose'], float) + noise)
    return data_dict


def true_noise(sc, f):
    rng = np.random.default_rng(int(sc) * 1000 + int(f))
    xy = rng.normal(0, _POS_STD, size=2); yaw = rng.normal(0, _ROT_STD)
    return np.array([xy[0], xy[1], yaw])


def _keep_only(x, record_len):
    new_x, off, rl = [], 0, []
    for n in record_len:
        n = int(n); new_x.append(x[off + _KEEP:off + _KEEP + 1]); rl.append(1); off += n
    return torch.cat(new_x, 0), torch.tensor(rl, device=record_len.device, dtype=record_len.dtype)


def install_v2xvit():
    from opencood.models.fuse_modules.fusion_in_one import V2XViTFusion
    ov = V2XViTFusion.forward
    def patched(self, x, record_len, aff):
        if _DESHIFT:
            x = x.clone()
            for idx, (cx, cy) in _DESHIFT.items():
                if idx < x.shape[0]: x[idx] = torch.roll(x[idx], (int(cx), int(cy)), dims=(-2, -1))
        if _CAPTURE: _CAP['x'] = x.detach().float().cpu()
        if _KEEP is not None:
            x2, rl2 = _keep_only(x, record_len); B = aff.shape[0]
            a2 = torch.stack([aff[b, _KEEP, _KEEP] for b in range(B)]).view(B, 1, 1, *aff.shape[3:])
            return ov(self, x2, rl2, a2)
        return ov(self, x, record_len, aff)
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


def centers(boxes):
    return boxes[:, :4, :2].mean(1).cpu().numpy() if boxes is not None and len(boxes) else np.zeros((0, 2))


def umeyama_rigid(P, Q):
    """rigid 2D (R, t) minimizing ||R P + t - Q||; returns (dx, dy, dyaw_deg) of that transform."""
    mp, mq = P.mean(0), Q.mean(0)
    H = (P - mp).T @ (Q - mq)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, d]) @ U.T
    t = mq - R @ mp
    return float(t[0]), float(t[1]), float(np.degrees(np.arctan2(R[1, 0], R[0, 0])))


def phase_corr_shift(a, b):
    A = torch.fft.fft2(a); B = torch.fft.fft2(b)
    R = A * torch.conj(B); R = R / (R.abs() + 1e-8)
    r = torch.fft.ifft2(R).real
    pk = torch.argmax(r).item(); H, W = r.shape
    sh = pk // W; sw = pk % W
    if sh > H // 2: sh -= H
    if sw > W // 2: sw -= W
    return -int(sh), -int(sw)


def emap(feat):
    return feat.pow(2).sum(0).sqrt()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--task_id", type=int, default=0); ap.add_argument("--num_tasks", type=int, default=1)
    ap.add_argument("--pos_std", type=float, default=3.0); ap.add_argument("--rot_std", type=float, default=5.0)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--model_dir", default="/path/to/CoAlign/opencood/logs/v2xsim_point_pillar_lidar_v2xvit_withnoise_2026_06_18_00_47_17")
    ap.add_argument("--val_pkl", default="/path/to/CoAlign/dataset/v2xsim2_info/v2xsim_infos_val.pkl")
    args = ap.parse_args()
    global _KEEP, _POSE_IDX, _POSE_SEED, _POS_STD, _ROT_STD, _POSE_CORR, _DESHIFT, _CAPTURE
    _POS_STD, _ROT_STD = args.pos_std, args.rot_std
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"task_{args.task_id:03d}_of_{args.num_tasks:03d}.jsonl"
    model, dataset, _ = S.build_v2xvit(args.model_dir, args.val_pkl, device); install_v2xvit()
    import opencood.utils.pose_utils as PU
    PU.add_noise_data_dict = _patched_add_noise
    for mn, mod in list(sys.modules.items()):
        if mod is not None and getattr(mod, "add_noise_data_dict", None) is not None and "pose_utils" not in mn:
            try: mod.add_noise_data_dict = _patched_add_noise
            except Exception: pass
    from opencood.utils import eval_utils
    idx = list(range(len(dataset)))[args.task_id::args.num_tasks]
    if args.smoke: idx = idx[:120]
    print(f"[setup] SE(2) repair, pos_std={_POS_STD} rot_std={_ROT_STD} mine={len(idx)}", flush=True)

    def run(sc, keep=None, pose_idx=None, corr=None, deshift=None, capture=False):
        global _KEEP, _POSE_IDX, _POSE_SEED, _POSE_CORR, _DESHIFT, _CAPTURE
        _KEEP, _POSE_IDX, _POSE_SEED = keep, pose_idx, int(sc)
        _POSE_CORR, _DESHIFT, _CAPTURE = corr, (deshift or {}), capture
        b = S.to_dev(dataset.collate_batch_test([dataset[int(sc)]]), device)
        with torch.no_grad(): out = model(b["ego"])
        pb, ps, gb = dataset.post_process(b, {"ego": out})
        rl = int(b["ego"]["record_len"].sum().item())
        return pb, ps, gb, rl

    sign = None; sign_votes = []           # self-calibrated against the KNOWN injected noise
    rows = []; t0 = time.time()
    for kk, sc in enumerate(idx):
        try:
            pb0, ps0, gb, rl = run(sc)
            if rl < 3 or pb0 is None or len(pb0) == 0: continue
            f = 0                                                     # faulty EGO throughout
            ap_clean = ap_of(pb0, ps0, gb, eval_utils)
            pbc, psc, _, _ = run(sc, pose_idx=f); ap_corrupt = ap_of(pbc, psc, gb, eval_utils)
            Dalone = [run(sc, keep=k, pose_idx=f)[0] for k in range(rl)]
            anomaly = {k: uncorrob_frac(Dalone[k], [Dalone[m] for m in range(rl) if m != k]) for k in range(rl)}
            kbest = max(anomaly, key=anomaly.get); hit = int(kbest == f)
            # repair A: phase-correlation translation de-shift on the ego feature
            _CAP.clear(); run(sc, pose_idx=f, capture=True); xf = _CAP.get('x')
            ap_fixA = float("nan"); est_cells = None
            if xf is not None and xf.shape[0] >= 2:
                oth = torch.stack([emap(xf[m]) for m in range(xf.shape[0]) if m != f], 0).mean(0)
                est_cells = phase_corr_shift(emap(xf[f]), oth)
                ap_fixA = ap_of(*run(sc, pose_idx=f, deshift={f: (int(est_cells[0]), int(est_cells[1]))})[:3], eval_utils)
            # repair B: CoAlign-style rigid box matching -> pose correction
            ap_fixB = float("nan"); n_pairs = 0; est_se2 = None
            Pf = centers(Dalone[f])
            Qc = np.concatenate([centers(Dalone[m]) for m in range(rl) if m != f], 0) if rl > 1 else np.zeros((0, 2))
            if len(Pf) >= 3 and len(Qc) >= 3:
                d = np.sqrt(((Pf[:, None, :] - Qc[None, :, :]) ** 2).sum(-1))
                j = d.argmin(1); m = d.min(1) < 8.0
                n_pairs = int(m.sum())
                if n_pairs >= 3:
                    dx, dy, dyaw = umeyama_rigid(Pf[m], Qc[j[m]])
                    est_se2 = (dx, dy, dyaw)
                    tn = true_noise(sc, f)
                    if sign is None:
                        e_pos = np.linalg.norm(np.array([dx, dy, dyaw]) - (-tn))
                        e_neg = np.linalg.norm(-np.array([dx, dy, dyaw]) - (-tn))
                        sign_votes.append(+1 if e_pos <= e_neg else -1)
                        if len(sign_votes) >= 10:
                            sign = +1 if sum(sign_votes) >= 0 else -1
                            print(f"[sign] calibrated to {sign:+d} from {len(sign_votes)} scenes", flush=True)
                    s_use = sign if sign is not None else (+1 if sign_votes and sum(sign_votes) >= 0 else +1)
                    corr = (s_use * dx, s_use * dy, s_use * dyaw)
                    ap_fixB = ap_of(*run(sc, pose_idx=f, corr=corr)[:3], eval_utils)
            rows.append({"scene": int(sc), "rl": rl, "ego_corrupted": 1,
                         "ap_clean": ap_clean, "ap_corrupt": ap_corrupt,
                         "ap_fix_phase": ap_fixA, "ap_fix_boxmatch": ap_fixB,
                         "hit_top1": hit, "n_pairs": n_pairs,
                         "est_se2": est_se2, "true_noise": true_noise(sc, f).tolist(),
                         "anomaly_f": float(anomaly[f]),
                         "anomaly_clean_max": float(max([anomaly[k] for k in range(rl) if k != f], default=0.0))})
        except Exception as e:
            print(f"[warn] {sc}: {type(e).__name__}: {e}", flush=True)
        if (kk + 1) % 25 == 0:
            print(f"[progress] {kk+1}/{len(idx)} rows={len(rows)} {(time.time()-t0)/60:.1f}min", flush=True)
            with out_path.open("w") as g:
                for r in rows: g.write(json.dumps(r) + "\n")
    with out_path.open("w") as g:
        for r in rows: g.write(json.dumps(r) + "\n")
    a = np.array([[r["ap_clean"], r["ap_corrupt"], r["ap_fix_phase"], r["ap_fix_boxmatch"]] for r in rows], float)
    print(f"[summary] n={len(rows)} clean={np.nanmean(a[:,0]):.3f} corrupt={np.nanmean(a[:,1]):.3f} "
          f"fixA_phase={np.nanmean(a[:,2]):.3f} fixB_boxmatch={np.nanmean(a[:,3]):.3f} "
          f"hit={np.mean([r['hit_top1'] for r in rows]):.3f}", flush=True)
    print(f"[done] {len(rows)} -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
