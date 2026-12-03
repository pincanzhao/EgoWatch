#!/usr/bin/env python3
"""R5 — faulty-EGO correction via FEATURE PHASE-CORRELATION (dense, robust). Replaces the sparse 3-box
offset vote (which gave only 0.327 on sparse faulty-ego, cell_err ~7.5) with a dense registration estimate:
capture the per-agent BEV features, phase-correlate the faulty agent's feature-energy map against the
consensus (mean of the other agents' feature maps) -> integer-cell shift -> inverse-roll -> re-fuse.
Ceiling = oracle-deshift (~clean). PASS: ap_corrected approaches ceiling, beats both removal floor and the
offset-vote 0.327.
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, ".")
import sweep_C_leverage as S
import extract_xagree as X

_KEEP = None; _DROP = None; _CORRUPT_SET = (); _DESHIFT = {}; _SHIFT = 6; _SCENE_SEED = 0
_CAPTURE = False; _CAP = {}; _PERSIST = True
_DIRS = [(1, 0), (0, 1), (1, 1), (1, -1), (-1, 0), (0, -1), (-1, 1), (-1, -1)]


def _dir_for(idx):
    # PERSIST: direction keyed by idx only -> SAME corruption every frame (persistent fault) for multi-frame mode
    key = (int(idx) * 17) if _PERSIST else (int(_SCENE_SEED) * 131 + int(idx) * 17)
    return _DIRS[key % len(_DIRS)]


def _apply(x):
    if _CORRUPT_SET or _DESHIFT:
        x = x.clone()
        for idx in _CORRUPT_SET:
            if idx < x.shape[0]:
                dx, dy = _dir_for(idx); x[idx] = torch.roll(x[idx], (dx * _SHIFT, dy * (_SHIFT // 2)), dims=(-2, -1))
        for idx, (cx, cy) in _DESHIFT.items():
            if idx < x.shape[0]: x[idx] = torch.roll(x[idx], (int(cx), int(cy)), dims=(-2, -1))
    if _CAPTURE: _CAP['x'] = x.detach().float().cpu()
    return x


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
        x = _apply(x)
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


def ap_of(pb, ps, gb, eu, iou=0.7):
    if pb is None or gb is None or len(pb) == 0 or len(gb) == 0: return float("nan")
    r = {iou: {"tp": [], "fp": [], "gt": 0, "score": []}}; eu.caluclate_tp_fp(pb, ps, gb, r, iou)
    try: ap, _, _ = eu.calculate_ap(r, iou)
    except TypeError: ap, _, _ = eu.calculate_ap(r, iou, False)
    return float(ap)


def phase_corr_shift(a, b):
    """integer (sh-2, sh-1) shift t s.t. roll(a, t) best aligns a to b, via FFT phase correlation. a,b: [H,W]."""
    A = torch.fft.fft2(a); B = torch.fft.fft2(b)
    R = A * torch.conj(B); R = R / (R.abs() + 1e-8)
    r = torch.fft.ifft2(R).real
    pk = torch.argmax(r).item(); H, W = r.shape
    sh = pk // W; sw = pk % W
    if sh > H // 2: sh -= H                                  # wrap to signed
    if sw > W // 2: sw -= W
    return -int(sh), -int(sw)        # shift that maps a->b is the negative of the peak location


def emap(feat):  # channel feature-energy map [H,W]
    return feat.pow(2).sum(0).sqrt()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", required=True); ap.add_argument("--task_id", type=int, default=0)
    ap.add_argument("--num_tasks", type=int, default=1); ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--shift", type=int, default=6); ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--tframes", type=int, default=1, help="temporal window: estimate rho over +-tframes//2 same-scenario frames, take MODE (persistent fault)")
    ap.add_argument("--ego_only", type=int, default=1, help="1=only test faulty-ego scenes (the killer regime)")
    ap.add_argument("--model_dir", default="/path/to/CoAlign/opencood/logs/v2xsim_point_pillar_lidar_v2xvit_withnoise_2026_06_18_00_47_17")
    ap.add_argument("--val_pkl", default="/path/to/CoAlign/dataset/v2xsim2_info/v2xsim_infos_val.pkl")
    args = ap.parse_args()
    global _KEEP, _DROP, _CORRUPT_SET, _DESHIFT, _SHIFT, _SCENE_SEED, _CAPTURE
    _SHIFT = args.shift
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"task_{args.task_id:03d}_of_{args.num_tasks:03d}.jsonl"
    model, dataset, _ = S.build_v2xvit(args.model_dir, args.val_pkl, device); install_v2xvit()
    from opencood.utils import eval_utils
    idx = list(range(len(dataset)))[args.task_id::args.num_tasks]
    if args.smoke: idx = idx[:300]
    rng = np.random.default_rng(args.seed)
    print(f"[setup] xcorr correction, mine={len(idx)}", flush=True)

    def run(sc, keep=None, drop=None, cset=(), deshift={}, capture=False):
        global _KEEP, _DROP, _CORRUPT_SET, _DESHIFT, _SCENE_SEED, _CAPTURE
        _KEEP, _DROP, _CORRUPT_SET, _DESHIFT, _SCENE_SEED, _CAPTURE = keep, drop, tuple(cset), dict(deshift), int(sc), capture
        b = S.to_dev(dataset.collate_batch_test([dataset[int(sc)]]), device)
        with torch.no_grad(): out = model(b["ego"])
        pb, ps, gb = dataset.post_process(b, {"ego": out})
        rl = int(b["ego"]["record_len"].sum().item())
        return pb, ps, gb, rl

    # scenario grouping for the temporal window (persistent fault -> rho constant across same-scenario frames)
    import collections
    try:
        import pickle; _val = pickle.load(open(args.val_pkl, "rb"))
        _sid = [S.scenario_id_v2xvit(_val[i]) for i in range(len(_val))]
    except Exception:
        _sid = [str(i // 100) for i in range(len(dataset))]
    _scen = collections.defaultdict(list)
    for i in range(len(_sid)): _scen[_sid[i]].append(i)
    sc2win = {}
    for s, ids in _scen.items():
        ids = sorted(ids); h = args.tframes // 2
        for j, i in enumerate(ids): sc2win[i] = ids[max(0, j - h):j + h + 1]

    def est_frame(scf, f):
        _CAP.clear(); run(scf, cset=[f], capture=True); xf = _CAP.get('x')
        if xf is None or xf.shape[0] <= f or xf.shape[0] < 2: return None
        rlf = xf.shape[0]; oth = [emap(xf[m]) for m in range(rlf) if m != f]
        if not oth: return None
        return phase_corr_shift(emap(xf[f]), torch.stack(oth, 0).mean(0))

    rows = []; t0 = time.time()
    for kk, sc in enumerate(idx):
        try:
            pb0, ps0, gb, rl = run(sc)
            if rl < 3 or pb0 is None or len(pb0) == 0: continue
            f = 0 if args.ego_only else int(rng.integers(0, rl))   # focus faulty-ego
            cset = [f]
            ap_clean = ap_of(pb0, ps0, gb, eval_utils)
            # capture corrupted features
            _CAP.clear(); pbc, psc, _, _ = run(sc, cset=cset, capture=True); ap_corrupt = ap_of(pbc, psc, gb, eval_utils)
            xfeat = _CAP.get('x')                                  # [N,C,H,W] corrupted features
            dx, dy = _dir_for(f); true_cells = np.array([dx * _SHIFT, dy * (_SHIFT // 2)])
            ap_oracle = ap_of(*run(sc, cset=cset, deshift={f: (-int(true_cells[0]), -int(true_cells[1]))})[:3], eval_utils)
            ap_drop = ap_of(*run(sc, drop=f, cset=cset)[:3], eval_utils)
            # PHASE-CORRELATION estimate over a temporal window of same-scenario frames; MODE = robust rho
            # (persistent fault -> true rho constant; exact single-frame estimates cluster, noisy ones scatter)
            win = sc2win.get(int(sc), [int(sc)])
            ests = [est_frame(w, f) for w in win]; ests = [e for e in ests if e is not None]
            if ests:
                est = collections.Counter(ests).most_common(1)[0][0]   # temporal mode
                deshift = {f: (int(est[0]), int(est[1]))}
                ap_corr = ap_of(*run(sc, cset=cset, deshift=deshift)[:3], eval_utils)
                cell_err = float(np.linalg.norm(np.array(est) - (-true_cells)))
            else:
                ap_corr = ap_drop; est = (0, 0); cell_err = float('nan')
            rows.append({"scene": int(sc), "rl": rl, "f": f, "ego_corrupted": int(f == 0),
                         "ap_clean": ap_clean, "ap_corrupt": ap_corrupt, "ap_drop_oracle": ap_drop,
                         "ap_oracle_deshift": ap_oracle, "ap_corrected": ap_corr,
                         "est": [int(est[0]), int(est[1])], "true": [-int(true_cells[0]), -int(true_cells[1])],
                         "cell_err": cell_err})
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
