#!/usr/bin/env python3
"""GO/NO-GO #1 (LOAD-BEARING): does the ANCHOR-FREE cross-consensus signal localize the unreliable agent
EVEN WHEN THE EGO IS CORRUPTED, and under a symmetric N>=2-corrupted MINORITY?

This is the one regime where ego-anchored intermediate-fusion reliability methods (CP-Guard, CP-uniGuard/
PASAC, MADE) structurally collapse (they verify subsets fused-WITH-ego, treating ego as a trusted reference).
The uncorrob_frac signal is ALREADY symmetric; the prior extractor merely (a) only ever corrupted a
collaborator (jstar in 1..rl-1) and (b) restricted argmax to collaborators. Here we:
  - choose the corrupted set over ALL agents INCLUDING the ego (token 0),
  - score ALL agents k=0..rl-1 and argmax over ALL,
  - support n_corrupt>=1 with INDEPENDENT per-agent shift directions (so corrupted agents don't
    accidentally corroborate each other — the realistic independent-fault case),
  - stratify localization accuracy by corrupted-EGO vs corrupted-COLLAB.
PASS (angle alive): corrupted-ego localization >> chance AND comparable to the clean-collab 0.957/1.000,
  AND the n_corrupt=2 minority case still localizes (clean majority corroborates).
FAIL (21st null, STOP): corrupted-ego or minority case degenerates to ~chance.
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, ".")
import sweep_C_leverage as S
import extract_xagree as X

_KEEP = None
_DROP = None
_CORRUPT_SET = ()      # tuple of token indices (in the per-scene token order) to corrupt
_SHIFT = 6
_SCENE_SEED = 0

# 8 distinct shift directions; corrupted agents get independent directions keyed by (scene, idx)
_DIRS = [(1, 0), (0, 1), (1, 1), (1, -1), (-1, 0), (0, -1), (-1, 1), (-1, -1)]


def _dir_for(idx):
    h = (int(_SCENE_SEED) * 131 + int(idx) * 17) % len(_DIRS)
    return _DIRS[h]


def _shift_set(x):
    if not _CORRUPT_SET:
        return x
    x = x.clone()
    for idx in _CORRUPT_SET:
        if idx is None or idx >= x.shape[0]:
            continue
        dx, dy = _dir_for(idx)
        x[idx] = torch.roll(x[idx], shifts=(dx * _SHIFT, dy * (_SHIFT // 2)), dims=(-2, -1))
    return x


def _keep_only(x, record_len):
    new_x, off, rl = [], 0, []
    for n in record_len:
        n = int(n); new_x.append(x[off + _KEEP:off + _KEEP + 1]); rl.append(1); off += n
    return torch.cat(new_x, 0), torch.tensor(rl, device=record_len.device, dtype=record_len.dtype)


def _drop(x, record_len):
    new_x, keep, off, rl = [], [], 0, []
    for n in record_len:
        n = int(n); idxs = [i for i in range(n) if i != _DROP]
        for i in idxs: new_x.append(x[off + i:off + i + 1])
        keep.append(idxs); rl.append(len(idxs)); off += n
    return torch.cat(new_x, 0), torch.tensor(rl, device=record_len.device, dtype=record_len.dtype), keep


def install_v2xvit():
    from opencood.models.fuse_modules.fusion_in_one import V2XViTFusion
    ov = V2XViTFusion.forward
    def patched(self, x, record_len, aff):
        x = _shift_set(x)
        if _KEEP is not None:
            x2, rl2 = _keep_only(x, record_len); B = aff.shape[0]
            a2 = torch.stack([aff[b, _KEEP, _KEEP] for b in range(B)]).view(B, 1, 1, *aff.shape[3:])
            return ov(self, x2, rl2, a2)
        if _DROP is None:
            return ov(self, x, record_len, aff)
        x2, rl2, keep = _drop(x, record_len); Lp = int(rl2.max()); B = aff.shape[0]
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
        if _KEEP is not None:
            x2, rl2 = _keep_only(x, record_len); off, new_p = 0, []
            for n in record_len:
                n = int(n); new_p.append(psm[off + _KEEP:off + _KEEP + 1]); off += n
            p2 = torch.cat(new_p, 0); B = t.shape[0]
            t2 = torch.stack([t[b, _KEEP, _KEEP] for b in range(B)]).view(B, 1, 1, *t.shape[3:])
            return ow(self, x2, p2, rl2, t2, backbone=backbone)
        if _DROP is None:
            return ow(self, x, psm, record_len, t, backbone=backbone)
        x2, rl2, keep = _drop(x, record_len); off, bi, new_p = 0, 0, []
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


def ap_of(pb, ps, gb, eu, iou=0.7):
    if pb is None or gb is None or len(pb) == 0 or len(gb) == 0: return float("nan")
    r = {iou: {"tp": [], "fp": [], "gt": 0, "score": []}}; eu.caluclate_tp_fp(pb, ps, gb, r, iou)
    try: ap, _, _ = eu.calculate_ap(r, iou)
    except TypeError: ap, _, _ = eu.calculate_ap(r, iou, False)
    return float(ap)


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
    ap.add_argument("--task_id", type=int, default=0); ap.add_argument("--num_tasks", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42); ap.add_argument("--shift", type=int, default=6)
    ap.add_argument("--n_corrupt", type=int, default=1, help="number of corrupted agents (>=1)")
    ap.add_argument("--min_agents", type=int, default=3, help="min agents/scene (set 2 for DAIR V2I detection)")
    ap.add_argument("--include_ego", type=int, default=1, help="1=corrupt set drawn over ALL agents incl ego")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--model_dir", default="/path/to/CoAlign/opencood/logs/v2xsim_point_pillar_lidar_v2xvit_withnoise_2026_06_18_00_47_17")
    ap.add_argument("--val_pkl", default="/path/to/CoAlign/dataset/v2xsim2_info/v2xsim_infos_val.pkl")
    ap.add_argument("--checkpoint", default="/path/to/checkpoints/where2comm_epoch29/net_epoch29.pth")
    ap.add_argument("--config", default="/path/to/OpenCOOD/opencood/hypes_yaml/point_pillar_where2comm.yaml")
    ap.add_argument("--data_dir", default="/path/to/data/opv2v/validate")
    args = ap.parse_args()
    global _KEEP, _DROP, _CORRUPT_SET, _SHIFT, _SCENE_SEED
    _SHIFT = args.shift
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"task_{args.task_id:03d}_of_{args.num_tasks:03d}.jsonl"
    if args.backbone == "v2xvit":
        model, dataset, _ = S.build_v2xvit(args.model_dir, args.val_pkl, device); install_v2xvit()
        try:
            import pickle; val = pickle.load(open(args.val_pkl, "rb"))
            meta = lambda sc: S.scenario_id_v2xvit(val[int(sc)])
        except Exception:                                   # DAIR (val is .json, not pkl) -> generic scene id
            meta = lambda sc: f"dair_{int(sc)//50}"
    else:
        model, dataset, _ = S.build_w2c(args.checkpoint, args.config, args.data_dir, device); install_w2c()
        meta = lambda sc: f"opv2v_{int(sc)//100}"
    from opencood.utils import eval_utils
    idx = list(range(len(dataset)))[args.task_id::args.num_tasks]
    if args.smoke: idx = idx[:120]
    rng = np.random.default_rng(args.seed)
    print(f"[setup] {args.backbone} mine={len(idx)} shift={_SHIFT} n_corrupt={args.n_corrupt} include_ego={args.include_ego}", flush=True)

    def run(sc, keep=None, drop=None, corrupt_set=()):
        global _KEEP, _DROP, _CORRUPT_SET, _SCENE_SEED
        _KEEP, _DROP, _CORRUPT_SET, _SCENE_SEED = keep, drop, tuple(corrupt_set), int(sc)
        b = S.to_dev(dataset.collate_batch_test([dataset[int(sc)]]), device)
        with torch.no_grad(): out = model(b["ego"])
        pb, ps, gb = dataset.post_process(b, {"ego": out})
        rl = int(b["ego"]["record_len"].sum().item())
        return pb, ps, gb, rl

    rows = []; t0 = time.time()
    for kk, sc in enumerate(idx):
        try:
            pb0, ps0, gb, rl = run(sc)
            if rl < args.min_agents or pb0 is None or len(pb0) == 0: continue   # need >=3 agents so a minority can be corrupt
            n_corr = min(args.n_corrupt, rl - 1)                   # keep a clean majority (>=2 clean)
            lo = 0 if args.include_ego else 1
            cand = list(range(lo, rl))
            cset = sorted(rng.choice(cand, size=n_corr, replace=False).tolist())
            ego_corrupted = int(0 in cset)
            ap_clean = ap_of(pb0, ps0, gb, eval_utils)
            pbc, psc, _, _ = run(sc, corrupt_set=cset)
            ap_corrupt = ap_of(pbc, psc, gb, eval_utils)
            # solo detections per agent WITH the corrupt set applied
            Dalone = [run(sc, keep=k, corrupt_set=cset)[0] for k in range(rl)]
            # OURS: anchor-free SYMMETRIC corroboration — score EVERY agent (incl ego) by uncorroboration
            #       with ALL others; argmax over ALL agents (the ego can be flagged).
            anomaly = {k: uncorrob_frac(Dalone[k], [Dalone[m] for m in range(rl) if m != k]) for k in range(rl)}
            order = sorted(anomaly, key=anomaly.get, reverse=True)
            topn = set(order[:n_corr]) if n_corr > 0 else set()     # predicted corrupted set
            hit_set = int(topn == set(cset))                        # exact-set localization
            kbest = order[0]
            hit_top1 = int(kbest in cset)                           # top-1 is a corrupted agent
            # DETECTION statistic (E1/E2): per-scene max anomaly + gap-to-second (the "is any agent faulty?"
            # signal). On a clean scene (cset=[]) this is the false-alarm control; on corrupt it should spike.
            a_top1 = float(anomaly[order[0]])
            a_top2 = float(anomaly[order[1]]) if len(order) > 1 else 0.0
            a_gap = a_top1 - a_top2                                  # standout of the most-anomalous agent
            a_mean_rest = float(np.mean([anomaly[k] for k in order[1:]])) if len(order) > 1 else 0.0
            a_z = (a_top1 - a_mean_rest) / (np.std([anomaly[k] for k in order]) + 1e-6)  # per-scene z-score
            # BASELINE (ego-anchored, the CP-Guard/PASAC essence): trust the EGO as reference; score each
            # COLLABORATOR by uncorroboration vs the ego ALONE; argmax over COLLABORATORS only (the ego,
            # being the reference, is structurally un-flaggable). When the ego is corrupted, the reference
            # is itself wrong -> it cannot identify the ego and tends to flag a clean collaborator.
            ea_anom = {k: uncorrob_frac(Dalone[k], [Dalone[0]]) for k in range(1, rl)}
            ea_order = sorted(ea_anom, key=ea_anom.get, reverse=True) if ea_anom else []
            ea_top = set(ea_order[:n_corr])
            ea_pred = ea_order[0] if ea_order else -1
            ea_hit_top1 = int(ea_pred in cset)
            ea_hit_set = int(ea_top == set(cset))
            # AP recovery: drop the top-1 predicted vs drop a true corrupted (oracle) vs random.
            # CLEAN control (cset=[]): skip AP-drop (no corruption to mitigate); detection stats still recorded.
            oracle_k = cset[0] if cset else None
            krand = int(rng.choice(cand))
            apdrop = {}
            if cset:
                for k in set([kbest, oracle_k, krand]):
                    try: apdrop[k] = ap_of(*run(sc, drop=k, corrupt_set=cset)[:3], eval_utils)
                    except Exception: apdrop[k] = float("nan")
            rows.append({"scene": int(sc), "scenario": meta(sc), "backbone": args.backbone, "rl": int(rl),
                         "n_corrupt": int(n_corr), "cset": cset, "ego_corrupted": ego_corrupted,
                         "is_clean": int(not cset),
                         "ap_clean": ap_clean, "ap_corrupt": ap_corrupt,
                         "kbest": int(kbest), "hit_top1": hit_top1, "hit_set": hit_set,
                         "ea_pred": int(ea_pred), "ea_hit_top1": ea_hit_top1, "ea_hit_set": ea_hit_set,
                         "ap_drop_pred": apdrop.get(kbest, float("nan")),
                         "ap_drop_oracle": apdrop.get(oracle_k, float("nan")),
                         "ap_drop_random": apdrop.get(krand, float("nan")),
                         "det_top1": a_top1, "det_top2": a_top2, "det_gap": a_gap, "det_z": float(a_z),
                         "anomaly_corrupt_min": float(min([anomaly[c] for c in cset], default=float("nan"))),
                         "anomaly_clean_max": float(max([anomaly[k] for k in range(rl) if k not in cset], default=0.0)),
                         "anomaly_ego": float(anomaly.get(0, float("nan")))})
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
