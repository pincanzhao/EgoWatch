#!/usr/bin/env python3
"""E5 — faithful EGO-ANCHORED baseline (CP-Guard/CP-uniGuard PASAC essence) vs OURS, on a corrupted agent
incl. EGO. PASAC reaches consensus AGAINST THE EGO's perception: it fuses subsets-WITH-ego and flags the
collaborator whose inclusion breaks agreement with the ego. We implement the pairwise consensus:
  pasac_inconsist[j] = fraction of fuse({ego,j}) detections NOT corroborated by ego-solo (the ego reference).
  PASAC predicts argmax over COLLABORATORS j (the ego is the reference -> never a candidate).
CALIBRATION GATE: on faulty-COLLABORATOR, PASAC must localize well (proves faithful impl, not a strawman).
HEADLINE: on faulty-EGO, the ego reference is itself wrong -> PASAC flags a CLEAN collaborator (hit=0) while
OURS (anchor-free symmetric corroboration) localizes the ego. Same frozen model, no training.
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, ".")
import sweep_C_leverage as S
import extract_xagree as X

_KEEPSET = None; _CORRUPT_SET = (); _SHIFT = 6; _SCENE_SEED = 0
_DIRS = [(1, 0), (0, 1), (1, 1), (1, -1), (-1, 0), (0, -1), (-1, 1), (-1, -1)]


def _dir_for(idx):
    return _DIRS[(int(_SCENE_SEED) * 131 + idx * 17) % len(_DIRS)]


def _shift_set(x):
    if not _CORRUPT_SET: return x
    x = x.clone()
    for idx in _CORRUPT_SET:
        if idx is None or idx >= x.shape[0]: continue
        dx, dy = _dir_for(idx)
        x[idx] = torch.roll(x[idx], shifts=(dx * _SHIFT, dy * (_SHIFT // 2)), dims=(-2, -1))
    return x


def _select(x, record_len, keepset):
    """keep exactly the tokens whose per-sample index is in keepset; return x', rl', kept-index-lists."""
    new_x, keep, off, rl = [], [], 0, []
    for n in record_len:
        n = int(n); idxs = [i for i in range(n) if i in keepset]
        for i in idxs: new_x.append(x[off + i:off + i + 1])
        keep.append(idxs); rl.append(len(idxs)); off += n
    return torch.cat(new_x, 0), torch.tensor(rl, device=record_len.device, dtype=record_len.dtype), keep


def install_v2xvit():
    from opencood.models.fuse_modules.fusion_in_one import V2XViTFusion
    ov = V2XViTFusion.forward
    def patched(self, x, record_len, aff):
        x = _shift_set(x)
        if _KEEPSET is None: return ov(self, x, record_len, aff)
        x2, rl2, keep = _select(x, record_len, _KEEPSET); Lp = int(rl2.max()); B = aff.shape[0]
        a2 = torch.zeros((B, Lp, Lp) + tuple(aff.shape[3:]), device=aff.device, dtype=aff.dtype)
        for b in range(B):
            for a, ia in enumerate(keep[b]):
                for c, ic in enumerate(keep[b]): a2[b, a, c] = aff[b, ia, ic]
        return ov(self, x2, rl2, a2)
    V2XViTFusion.forward = patched


def install_w2c():
    from opencood.models.fuse_modules.where2comm_fuse import Where2comm
    ow = Where2comm.forward
    def patched(self, x, psm, record_len, t, backbone=None):
        x = _shift_set(x)
        if _KEEPSET is None: return ow(self, x, psm, record_len, t, backbone=backbone)
        x2, rl2, keep = _select(x, record_len, _KEEPSET); off, bi, new_p = 0, 0, []
        for n in record_len:
            n = int(n)
            for i in keep[bi]: new_p.append(psm[off + i:off + i + 1])
            off += n; bi += 1
        p2 = torch.cat(new_p, 0); Lp = int(rl2.max()); B = t.shape[0]
        t2 = torch.zeros((B, Lp, Lp) + tuple(t.shape[3:]), device=t.device, dtype=t.dtype)
        for b in range(B):
            for a, ia in enumerate(keep[b]):
                for c, ic in enumerate(keep[b]): t2[b, a, c] = t[b, ia, ic]
        return ow(self, x2, p2, rl2, t2, backbone=backbone)
    Where2comm.forward = patched


def uncorrob_frac(Dk, others):
    if Dk is None or len(Dk) == 0: return 0.0
    allb = [b for b in others if b is not None and len(b) > 0]
    if not allb: return 1.0
    cat = torch.cat(allb, 0); m, _ = X.match_a_to_b(Dk, cat, 0.5)
    return float((~m).mean())


def uncorrob_vs(A, B):
    """fraction of A's boxes NOT matched (IoU>=0.5) by B (asymmetric, A vs reference B)."""
    if A is None or len(A) == 0: return 0.0
    if B is None or len(B) == 0: return 1.0
    m, _ = X.match_a_to_b(A, B, 0.5); return float((~m).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", choices=["v2xvit", "w2c"], required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--task_id", type=int, default=0); ap.add_argument("--num_tasks", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42); ap.add_argument("--shift", type=int, default=6)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--model_dir", default="/path/to/CoAlign/opencood/logs/v2xsim_point_pillar_lidar_v2xvit_withnoise_2026_06_18_00_47_17")
    ap.add_argument("--val_pkl", default="/path/to/CoAlign/dataset/v2xsim2_info/v2xsim_infos_val.pkl")
    ap.add_argument("--checkpoint", default="/path/to/checkpoints/where2comm_epoch29/net_epoch29.pth")
    ap.add_argument("--config", default="/path/to/OpenCOOD/opencood/hypes_yaml/point_pillar_where2comm.yaml")
    ap.add_argument("--data_dir", default="/path/to/data/opv2v/validate")
    args = ap.parse_args()
    global _KEEPSET, _CORRUPT_SET, _SHIFT, _SCENE_SEED
    _SHIFT = args.shift
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"task_{args.task_id:03d}_of_{args.num_tasks:03d}.jsonl"
    if args.backbone == "v2xvit":
        model, dataset, _ = S.build_v2xvit(args.model_dir, args.val_pkl, device); install_v2xvit()
        import pickle; val = pickle.load(open(args.val_pkl, "rb"))
        meta = lambda sc: S.scenario_id_v2xvit(val[int(sc)])
    else:
        model, dataset, _ = S.build_w2c(args.checkpoint, args.config, args.data_dir, device); install_w2c()
        meta = lambda sc: f"opv2v_{int(sc)//100}"
    idx = list(range(len(dataset)))[args.task_id::args.num_tasks]
    if args.smoke: idx = idx[:120]
    rng = np.random.default_rng(args.seed)
    print(f"[setup] {args.backbone} mine={len(idx)} shift={_SHIFT}", flush=True)

    def run(sc, keepset, cset):
        global _KEEPSET, _CORRUPT_SET, _SCENE_SEED
        _KEEPSET, _CORRUPT_SET, _SCENE_SEED = (set(keepset) if keepset is not None else None), tuple(cset), int(sc)
        b = S.to_dev(dataset.collate_batch_test([dataset[int(sc)]]), device)
        with torch.no_grad(): out = model(b["ego"])
        pb, _, _ = dataset.post_process(b, {"ego": out})
        return pb

    rows = []; t0 = time.time()
    for kk, sc in enumerate(idx):
        try:
            rl = int(S.to_dev(dataset.collate_batch_test([dataset[int(sc)]]), device)["ego"]["record_len"].sum().item())
            if rl < 3: continue
            jstar = int(rng.integers(0, rl)); cset = [jstar]
            ego_solo = run(sc, {0}, cset)                                   # ego reference (corrupted iff jstar==0)
            # OURS: anchor-free symmetric corroboration (solo each agent)
            Dalone = [run(sc, {k}, cset) for k in range(rl)]
            ours = {k: uncorrob_frac(Dalone[k], [Dalone[m] for m in range(rl) if m != k]) for k in range(rl)}
            ours_pred = max(ours, key=ours.get)
            # PASAC (ego-anchored): score each COLLABORATOR by inconsistency of fuse({ego,j}) with ego_solo
            pasac = {}
            for j in range(1, rl):
                fej = run(sc, {0, j}, cset)
                pasac[j] = uncorrob_vs(fej, ego_solo)
            pasac_pred = max(pasac, key=pasac.get) if pasac else -1
            # MADE (ego-anchored hypothesis test): score each COLLABORATOR by its SOLO detections' inconsistency
            # vs the ego reference (distinct from PASAC's fuse-with-ego). Also ego-anchored -> can't flag the ego.
            made = {j: uncorrob_vs(Dalone[j], ego_solo) for j in range(1, rl)}
            made_pred = max(made, key=made.get) if made else -1
            rows.append({"scene": int(sc), "scenario": meta(sc), "backbone": args.backbone, "rl": rl,
                         "jstar": jstar, "ego_corrupted": int(jstar == 0),
                         "ours_hit": int(ours_pred == jstar), "pasac_hit": int(pasac_pred == jstar),
                         "made_hit": int(made_pred == jstar), "made_pred": int(made_pred),
                         "ours_pred": int(ours_pred), "pasac_pred": int(pasac_pred),
                         "ours_jstar": float(ours.get(jstar, np.nan)),
                         "pasac_jstar": float(pasac.get(jstar, np.nan)) if jstar >= 1 else float("nan")})
        except Exception as e:
            print(f"[warn] scene {sc}: {type(e).__name__}: {e}", flush=True)
        if (kk + 1) % 25 == 0:
            print(f"[progress] {kk+1}/{len(idx)} rows={len(rows)} {(time.time()-t0)/60:.1f}min", flush=True)
            with out_path.open("w") as f:
                for r in rows: f.write(json.dumps(r) + "\n")
    with out_path.open("w") as f:
        for r in rows: f.write(json.dumps(r) + "\n")
    print(f"[done] {len(rows)} -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
