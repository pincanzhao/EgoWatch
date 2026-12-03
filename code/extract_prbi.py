#!/usr/bin/env python3
"""E8 — PRBI (temporal preceding-frame) vs OURS (single-frame symmetric corroboration) on a PERSISTENT
faulty agent (incl. ego). Thesis: a persistent fault (same feature-shift every frame) is TEMPORALLY
SELF-CONSISTENT — after ego-motion warp, an agent's frame-to-frame detections still match (both equally
shifted) -> PRBI's temporal-discrepancy signal stays ~benign -> BLIND. Ours compares an agent to OTHERS at
ONE frame -> catches it. Control arm: a TIME-VARYING fault (shift direction changes each frame) -> PRBI
recovers (not a strawman).

PRBI_k  = 1 - mean_t Jaccard( warp(D_k^{t-1} -> frame t), D_k^t )   [agent k temporal inconsistency]
OURS_k  = uncorrob_frac( D_k^{mid}, {D_j^{mid}}_{j!=k} )            [single-frame cross-agent]
Localize: argmax_k score; hit = (argmax == corrupted). Detection: max_k score, corrupt vs clean window.
PASS: PRBI persistent-fault localization ~chance AND AUROC ~0.5; OURS ~0.9-1.0. PRBI time-varying ~high.
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch, pickle
sys.path.insert(0, ".")
import sweep_C_leverage as S
import extract_xagree as X

_KEEP = None; _CORRUPT_SET = (); _SHIFT = 6; _SCENE_SEED = 0; _PERSIST = True
_DIRS = [(1, 0), (0, 1), (1, 1), (1, -1), (-1, 0), (0, -1), (-1, 1), (-1, -1)]


def _dir_for(idx):
    key = (idx * 17) if _PERSIST else (int(_SCENE_SEED) * 131 + idx * 17)  # PERSIST: idx-only -> same every frame
    return _DIRS[key % len(_DIRS)]


def _shift_set(x):
    if not _CORRUPT_SET: return x
    x = x.clone()
    for idx in _CORRUPT_SET:
        if idx is None or idx >= x.shape[0]: continue
        dx, dy = _dir_for(idx)
        x[idx] = torch.roll(x[idx], shifts=(dx * _SHIFT, dy * (_SHIFT // 2)), dims=(-2, -1))
    return x


def _keep_only(x, record_len):
    new_x, off, rl = [], 0, []
    for n in record_len:
        n = int(n); new_x.append(x[off + _KEEP:off + _KEEP + 1]); rl.append(1); off += n
    return torch.cat(new_x, 0), torch.tensor(rl, device=record_len.device, dtype=record_len.dtype)


def install_v2xvit():
    from opencood.models.fuse_modules.fusion_in_one import V2XViTFusion
    ov = V2XViTFusion.forward
    def patched(self, x, record_len, aff):
        x = _shift_set(x)
        if _KEEP is not None:
            x2, rl2 = _keep_only(x, record_len); B = aff.shape[0]
            a2 = torch.stack([aff[b, _KEEP, _KEEP] for b in range(B)]).view(B, 1, 1, *aff.shape[3:])
            return ov(self, x2, rl2, a2)
        return ov(self, x, record_len, aff)
    V2XViTFusion.forward = patched


def install_w2c():
    from opencood.models.fuse_modules.where2comm_fuse import Where2comm
    ow = Where2comm.forward
    def patched(self, x, psm, record_len, t, backbone=None):
        x = _shift_set(x)
        if _KEEP is not None:
            x2, rl2 = _keep_only(x, record_len); off, new_p = 0, []
            for n in record_len:
                n = int(n); new_p.append(psm[off + _KEEP:off + _KEEP + 1]); off += n
            p2 = torch.cat(new_p, 0); B = t.shape[0]
            t2 = torch.stack([t[b, _KEEP, _KEEP] for b in range(B)]).view(B, 1, 1, *t.shape[3:])
            return ow(self, x2, p2, rl2, t2, backbone=backbone)
        return ow(self, x, psm, record_len, t, backbone=backbone)
    Where2comm.forward = patched


def to_np(b):
    return b.detach().cpu().numpy() if torch.is_tensor(b) else np.asarray(b)


def warp_boxes(boxes, pose_prev, pose_cur):
    """warp detection boxes [N,8,3] corners from prev ego frame to cur ego frame via SE(3) ego poses."""
    if boxes is None or len(boxes) == 0: return boxes
    b = to_np(boxes)                                         # [N,8,3]
    T = np.linalg.inv(pose_cur) @ pose_prev                  # prev-ego -> cur-ego
    N = b.shape[0]; pts = b.reshape(-1, 3)
    ph = np.concatenate([pts, np.ones((len(pts), 1))], axis=1)
    w = (T @ ph.T).T[:, :3].reshape(N, 8, 3)
    return torch.tensor(w, dtype=torch.float32)


def jaccard_iou(D_cur, D_prev_warped, thr=0.3):
    """temporal IoU Jaccard: fraction of boxes matched (IoU>=thr) between current and warped-previous."""
    na = 0 if D_cur is None else len(D_cur); nb = 0 if D_prev_warped is None else len(D_prev_warped)
    if na == 0 and nb == 0: return 1.0
    if na == 0 or nb == 0: return 0.0
    m, _ = X.match_a_to_b(D_cur, D_prev_warped, thr)
    matched = int(m.sum())
    return matched / (na + nb - matched)


def uncorrob_frac(Dk, others):
    if Dk is None or len(Dk) == 0: return 0.0
    allb = [b for b in others if b is not None and len(b) > 0]
    if not allb: return 1.0
    cat = torch.cat(allb, 0); m, _ = X.match_a_to_b(Dk, cat, 0.5)
    return float((~m).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", choices=["v2xvit", "w2c"], required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--twin", type=int, default=3); ap.add_argument("--stride", type=int, default=10)
    ap.add_argument("--shift", type=int, default=6); ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--mode", choices=["persistent", "varying"], default="persistent")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--model_dir", default="/path/to/CoAlign/opencood/logs/v2xsim_point_pillar_lidar_v2xvit_withnoise_2026_06_18_00_47_17")
    ap.add_argument("--val_pkl", default="/path/to/CoAlign/dataset/v2xsim2_info/v2xsim_infos_val.pkl")
    args = ap.parse_args()
    global _KEEP, _CORRUPT_SET, _SHIFT, _SCENE_SEED, _PERSIST
    _SHIFT = args.shift; _PERSIST = (args.mode == "persistent")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    assert args.backbone == "v2xvit", "E8 temporal: V2X-Sim (v2xvit) has the pose pkl; w2c later."
    model, dataset, _ = S.build_v2xvit(args.model_dir, args.val_pkl, device); install_v2xvit()
    val = pickle.load(open(args.val_pkl, "rb"))
    sid = [S.scenario_id_v2xvit(val[i]) for i in range(len(val))]
    pose = [np.asarray(val[i]["lidar_pose_1"], float) for i in range(len(val))]  # ego pose per frame
    from collections import defaultdict
    scen = defaultdict(list)
    for i in range(len(val)): scen[sid[i]].append(i)
    rng = np.random.default_rng(args.seed)

    def solo(sc, k, cset):
        global _KEEP, _CORRUPT_SET, _SCENE_SEED
        _KEEP, _CORRUPT_SET, _SCENE_SEED = k, tuple(cset), int(sc)
        b = S.to_dev(dataset.collate_batch_test([dataset[int(sc)]]), device)
        with torch.no_grad(): out = model(b["ego"])
        pb, _, _ = dataset.post_process(b, {"ego": out})
        return pb

    def rl_of(sc):
        b = dataset[int(sc)]; return int(np.asarray(b["record_len"]).sum()) if "record_len" in b else None

    rows = []; t0 = time.time(); windows = []
    for s, idxs in scen.items():
        idxs = sorted(idxs)
        for st in range(0, len(idxs) - args.twin, args.stride):
            windows.append(idxs[st:st + args.twin])
    if args.smoke: windows = windows[:20]
    print(f"[setup] {args.backbone} mode={args.mode} windows={len(windows)} twin={args.twin}", flush=True)

    for wi, win in enumerate(windows):
        try:
            # determine agent count from middle frame
            mid = win[len(win) // 2]
            b0 = S.to_dev(dataset.collate_batch_test([dataset[int(mid)]]), device)
            rl = int(b0["ego"]["record_len"].sum().item())
            if rl < 3: continue
            for corrupt_mode, cset in [("clean", []), ("corrupt", None)]:
                if cset is None:
                    jstar = int(rng.integers(0, rl)); cset = [jstar]
                else:
                    jstar = -1
                # OURS: single-frame corroboration at mid
                Dmid = [solo(mid, k, cset) for k in range(rl)]
                ours = {k: uncorrob_frac(Dmid[k], [Dmid[m] for m in range(rl) if m != k]) for k in range(rl)}
                # PRBI: per-agent temporal inconsistency across the window (ego-motion warped)
                prbi = {}
                for k in range(rl):
                    jacs = []
                    Dprev = None                            # (frame, boxes)
                    for f in win:
                        Dk = solo(f, k, cset) if f != mid else Dmid[k]
                        if Dprev is not None:
                            warped = warp_boxes(Dprev[1], pose[Dprev[0]], pose[f])
                            jacs.append(jaccard_iou(Dk, warped))
                        Dprev = (f, Dk)
                    prbi[k] = 1.0 - float(np.mean(jacs)) if jacs else 0.0
                ours_pred = max(ours, key=ours.get); prbi_pred = max(prbi, key=prbi.get)
                rows.append({"scenario": s, "win": [int(x) for x in win], "rl": rl, "mode": args.mode,
                             "arm": corrupt_mode, "jstar": int(jstar), "ego_corrupted": int(jstar == 0),
                             "ours_max": float(max(ours.values())), "prbi_max": float(max(prbi.values())),
                             "ours_hit": int(ours_pred == jstar), "prbi_hit": int(prbi_pred == jstar),
                             "ours_jstar": float(ours.get(jstar, np.nan)) if jstar >= 0 else np.nan,
                             "prbi_jstar": float(prbi.get(jstar, np.nan)) if jstar >= 0 else np.nan})
        except Exception as e:
            print(f"[warn] win {win}: {type(e).__name__}: {e}", flush=True)
        if (wi + 1) % 10 == 0:
            print(f"[progress] {wi+1}/{len(windows)} rows={len(rows)} {(time.time()-t0)/60:.1f}min", flush=True)
            with (out_dir / "rows.jsonl").open("w") as f:
                for r in rows: f.write(json.dumps(r) + "\n")
    with (out_dir / "rows.jsonl").open("w") as f:
        for r in rows: f.write(json.dumps(r) + "\n")
    print(f"[done] {len(rows)} rows -> {out_dir}/rows.jsonl", flush=True)


if __name__ == "__main__":
    main()
