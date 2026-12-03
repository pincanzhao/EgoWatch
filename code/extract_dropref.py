#!/usr/bin/env python3
"""REBUTTAL PROBE (R-VUhR) — is the near-zero drop-EGO AP in Table 7 a coordinate artifact?

Mechanism under test: CoAlign's V2XViTFusion warps every feature by row 0 of the normalized affine
matrix (the first remaining agent after _drop). Reviewer VUhR asks whether, with proj_first: false,
dropping the ego re-references fusion to agent 1's frame while GT stays in the ego frame.

This script runs the SAME sparse faulty-ego scene set as extract_correct_xcorr --smoke and reports
per scene:
  ap_clean, ap_corrupt,
  ap_drop_asis  = drop ego, affine subset exactly as released (reference = first remaining agent),
  ap_drop_ref   = drop ego, row 0 of the subset overwritten with aff[b, 0(=orig ego), kept] so the
                  warp target is the ORIGINAL ego frame (predictions decoded where GT lives).
It also prints the raw affine stats of the first scenes: if aff is identity the two drops must tie
(collapse is genuine coverage loss); if aff is real and ap_drop_ref >> ap_drop_asis the released
removal row is (partly) a frame artifact and ap_drop_ref is the corrected number.
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, ".")
import sweep_C_leverage as S

_DROP = None; _REF_EGO = False; _CORRUPT_SET = (); _SHIFT = 6; _SCENE_SEED = 0; _PERSIST = True
_AFF_STATS = []
_DIRS = [(1, 0), (0, 1), (1, 1), (1, -1), (-1, 0), (0, -1), (-1, 1), (-1, -1)]


def _dir_for(idx):
    key = (int(idx) * 17) if _PERSIST else (int(_SCENE_SEED) * 131 + int(idx) * 17)
    return _DIRS[key % len(_DIRS)]


def _apply(x):
    if _CORRUPT_SET:
        x = x.clone()
        for idx in _CORRUPT_SET:
            if idx < x.shape[0]:
                dx, dy = _dir_for(idx); x[idx] = torch.roll(x[idx], (dx * _SHIFT, dy * (_SHIFT // 2)), dims=(-2, -1))
    return x


def _drop_feats(x, record_len, drop):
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
        x = _apply(x)
        if len(_AFF_STATS) < 3:                           # raw affine diagnostics, first scenes only
            L = int(record_len[0]); eye = torch.eye(2, 3, device=aff.device, dtype=aff.dtype)
            dev = (aff[0, :L, :L] - eye).abs()
            _AFF_STATS.append({"L": L, "max_dev_from_identity": float(dev.max()),
                               "offdiag_translation_max": float(aff[0, :L, :L, :, 2].abs().max())})
        if _DROP is None: return ov(self, x, record_len, aff)
        x2, rl2, keep = _drop_feats(x, record_len, _DROP); Lp = int(rl2.max()); B = aff.shape[0]
        a2 = torch.zeros((B, Lp, Lp) + tuple(aff.shape[3:]), device=aff.device, dtype=aff.dtype)
        for b in range(B):
            for a, ia in enumerate(keep[b]):
                for c, ic in enumerate(keep[b]): a2[b, a, c] = aff[b, ia, ic]
            if _REF_EGO:
                for c, ic in enumerate(keep[b]): a2[b, 0, c] = aff[b, _DROP, ic]   # target = dropped ego frame
        return ov(self, x2, rl2, a2)
    V2XViTFusion.forward = patched


def ap_of(pb, ps, gb, eu, iou=0.7):
    if pb is None or gb is None or len(pb) == 0 or len(gb) == 0: return float("nan")
    r = {iou: {"tp": [], "fp": [], "gt": 0, "score": []}}; eu.caluclate_tp_fp(pb, ps, gb, r, iou)
    try: ap, _, _ = eu.calculate_ap(r, iou)
    except TypeError: ap, _, _ = eu.calculate_ap(r, iou, False)
    return float(ap)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", required=True); ap.add_argument("--task_id", type=int, default=0)
    ap.add_argument("--num_tasks", type=int, default=1); ap.add_argument("--shift", type=int, default=6)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--model_dir", default="/path/to/CoAlign/opencood/logs/v2xsim_point_pillar_lidar_v2xvit_withnoise_2026_06_18_00_47_17")
    ap.add_argument("--val_pkl", default="/path/to/CoAlign/dataset/v2xsim2_info/v2xsim_infos_val.pkl")
    args = ap.parse_args()
    global _DROP, _REF_EGO, _CORRUPT_SET, _SHIFT, _SCENE_SEED
    _SHIFT = args.shift
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"task_{args.task_id:03d}_of_{args.num_tasks:03d}.jsonl"
    model, dataset, _ = S.build_v2xvit(args.model_dir, args.val_pkl, device); install_v2xvit()
    from opencood.utils import eval_utils
    idx = list(range(len(dataset)))[args.task_id::args.num_tasks]
    if args.smoke: idx = idx[:300]
    print(f"[setup] dropref probe, mine={len(idx)}", flush=True)

    def run(sc, drop=None, ref=False, cset=()):
        global _DROP, _REF_EGO, _CORRUPT_SET, _SCENE_SEED
        _DROP, _REF_EGO, _CORRUPT_SET, _SCENE_SEED = drop, ref, tuple(cset), int(sc)
        b = S.to_dev(dataset.collate_batch_test([dataset[int(sc)]]), device)
        with torch.no_grad(): out = model(b["ego"])
        pb, ps, gb = dataset.post_process(b, {"ego": out})
        rl = int(b["ego"]["record_len"].sum().item())
        return pb, ps, gb, rl

    rows = []; t0 = time.time()
    for kk, sc in enumerate(idx):
        try:
            pb0, ps0, gb, rl = run(sc)
            if rl < 3 or pb0 is None or len(pb0) == 0: continue
            if kk < 5: print(f"[aff] scene {sc}: {_AFF_STATS[-1] if _AFF_STATS else 'n/a'}", flush=True)
            f = 0                                                  # faulty EGO, same as Table 7
            ap_clean = ap_of(pb0, ps0, gb, eval_utils)
            pbc, psc, _, _ = run(sc, cset=[f]); ap_corrupt = ap_of(pbc, psc, gb, eval_utils)
            ap_asis = ap_of(*run(sc, drop=f, cset=[f])[:3], eval_utils)
            ap_ref = ap_of(*run(sc, drop=f, ref=True, cset=[f])[:3], eval_utils)
            rows.append({"scene": int(sc), "rl": rl, "ap_clean": ap_clean, "ap_corrupt": ap_corrupt,
                         "ap_drop_asis": ap_asis, "ap_drop_ref": ap_ref})
        except Exception as e:
            print(f"[warn] {sc}: {type(e).__name__}: {e}", flush=True)
        if (kk + 1) % 25 == 0:
            print(f"[progress] {kk+1}/{len(idx)} rows={len(rows)} {(time.time()-t0)/60:.1f}min", flush=True)
            with out_path.open("w") as g:
                for r in rows: g.write(json.dumps(r) + "\n")
    with out_path.open("w") as g:
        for r in rows: g.write(json.dumps(r) + "\n")
    a = np.array([[r["ap_clean"], r["ap_corrupt"], r["ap_drop_asis"], r["ap_drop_ref"]] for r in rows], float)
    print(f"[summary] n={len(rows)} clean={np.nanmean(a[:,0]):.3f} corrupt={np.nanmean(a[:,1]):.3f} "
          f"drop_asis={np.nanmean(a[:,2]):.3f} drop_ref={np.nanmean(a[:,3]):.3f}", flush=True)
    print(f"[done] {len(rows)} -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
