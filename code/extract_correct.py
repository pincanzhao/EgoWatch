#!/usr/bin/env python3
"""E3 — faulty-EGO CORRECTION via detection-offset voting (the V2X-Sim killer: faulty-ego AP 0.029,
removal can't recover -> oracle-drop 0.032). Estimate the flagged agent's rigid feature-shift from the
offset between its solo detections and the consensus (others' detections), convert meters->feature cells,
inverse-roll its feature, re-fuse.

Pipeline per faulty agent f (incl ego):
  Dk = solo(f) (corrupted); Cons = union of others' solo dets. If |Dk|<3 or |Cons|<3 -> FALLBACK drop f.
  vote pairwise center offsets (cons - k), 2D-histogram peak -> (dx_m,dy_m) meters.
  cells = round( inv(M) @ [dx_m,dy_m] ) where M is the empirically-calibrated cell->meter map.
  re-fuse with deshift roll on f -> ap_corrected.
Ceilings/floors logged: ap_clean, ap_corrupt, ap_drop_oracle (removal floor), ap_oracle_deshift (exact
inverse roll = mechanism ceiling), ap_corrected (ours). PASS: mean ap_corrected > 0.2 AND >> drop floor.
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, ".")
import sweep_C_leverage as S
import extract_xagree as X

_KEEP = None; _CORRUPT_SET = (); _DESHIFT = {}; _SHIFT = 6; _SCENE_SEED = 0
_DIRS = [(1, 0), (0, 1), (1, 1), (1, -1), (-1, 0), (0, -1), (-1, 1), (-1, -1)]


def _dir_for(idx):
    return _DIRS[(int(_SCENE_SEED) * 131 + idx * 17) % len(_DIRS)]


def _apply(x):
    if not _CORRUPT_SET and not _DESHIFT: return x
    x = x.clone()
    for idx in _CORRUPT_SET:
        if idx < x.shape[0]:
            dx, dy = _dir_for(idx); x[idx] = torch.roll(x[idx], (dx * _SHIFT, dy * (_SHIFT // 2)), dims=(-2, -1))
    for idx, (cx, cy) in _DESHIFT.items():
        if idx < x.shape[0]:
            x[idx] = torch.roll(x[idx], (int(cx), int(cy)), dims=(-2, -1))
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


_DROP = None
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


def to_np(b): return b.detach().cpu().numpy() if torch.is_tensor(b) else np.asarray(b)
def centers(boxes):
    if boxes is None or len(boxes) == 0: return np.zeros((0, 2))
    b = to_np(boxes); n = b.shape[0]
    return b.reshape(n, -1, b.shape[-1]).mean(axis=1)[:, :2]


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


def vote_offsets_topk(ck, cc, K=4, max_off=12.0, binsz=0.5):
    """return up to K candidate rigid (dx,dy)-meter offsets = densest pairwise (cons - k) histogram bins."""
    if len(ck) < 3 or len(cc) < 3: return []
    offs = (cc[None, :, :] - ck[:, None, :]).reshape(-1, 2)
    offs = offs[np.linalg.norm(offs, axis=1) <= max_off]
    if len(offs) < 3: return []
    edges = np.arange(-max_off, max_off + binsz, binsz)
    H, xe, ye = np.histogram2d(offs[:, 0], offs[:, 1], bins=[edges, edges])
    flat = np.argsort(H.ravel())[::-1][:K]
    cands = []
    for fi in flat:
        if H.ravel()[fi] <= 0: break
        bi = np.unravel_index(fi, H.shape)
        cx = 0.5 * (xe[bi[0]] + xe[bi[0] + 1]); cy = 0.5 * (ye[bi[1]] + ye[bi[1] + 1])
        sel = offs[(np.abs(offs[:, 0] - cx) <= binsz) & (np.abs(offs[:, 1] - cy) <= binsz)]
        cands.append(sel.mean(axis=0) if len(sel) else np.array([cx, cy]))
    return cands


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", choices=["v2xvit", "w2c"], default="v2xvit")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--task_id", type=int, default=0); ap.add_argument("--num_tasks", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42); ap.add_argument("--shift", type=int, default=6)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--ego_only", type=int, default=0)
    ap.add_argument("--model_dir", default="/path/to/CoAlign/opencood/logs/v2xsim_point_pillar_lidar_v2xvit_withnoise_2026_06_18_00_47_17")
    ap.add_argument("--val_pkl", default="/path/to/CoAlign/dataset/v2xsim2_info/v2xsim_infos_val.pkl")
    args = ap.parse_args()
    global _KEEP, _DROP, _CORRUPT_SET, _DESHIFT, _SHIFT, _SCENE_SEED
    _SHIFT = args.shift
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"task_{args.task_id:03d}_of_{args.num_tasks:03d}.jsonl"
    model, dataset, _ = S.build_v2xvit(args.model_dir, args.val_pkl, device); install_v2xvit()
    import pickle; val = pickle.load(open(args.val_pkl, "rb"))
    meta = lambda sc: S.scenario_id_v2xvit(val[int(sc)])
    from opencood.utils import eval_utils
    idx = list(range(len(dataset)))[args.task_id::args.num_tasks]
    if args.smoke: idx = idx[:300]
    rng = np.random.default_rng(args.seed)

    def run(sc, keep=None, drop=None, cset=(), deshift={}):
        global _KEEP, _DROP, _CORRUPT_SET, _DESHIFT, _SCENE_SEED
        _KEEP, _DROP, _CORRUPT_SET, _DESHIFT, _SCENE_SEED = keep, drop, tuple(cset), dict(deshift), int(sc)
        b = S.to_dev(dataset.collate_batch_test([dataset[int(sc)]]), device)
        with torch.no_grad(): out = model(b["ego"])
        return dataset.post_process(b, {"ego": out})

    # ---- CALIBRATE cell->meter map M (probe known rolls on a clean agent) ----
    K = 4; probes = {"-2": [], "-1": []}
    for sc in idx[:30]:
        try:
            base = run(sc, keep=0)[0]; cb = centers(base)
            if len(cb) < 3: continue
            for dim, key in [((-2,), "-2"), ((-1,), "-1")]:
                _DESHIFT = {}; _SCENE_SEED = int(sc)
                # roll agent-0 by +K on this dim via deshift mechanism (no corruption)
                roll = (K, 0) if key == "-2" else (0, K)
                r = run(sc, keep=0, deshift={0: roll})[0]; cr = centers(r)
                if len(cr) < 3: continue
                d = np.linalg.norm(cr[:, None] - cb[None], axis=2); mt = []
                for i in range(len(cr)):
                    j = int(np.argmin(d[i]))
                    if d[i, j] < 8: mt.append(cr[i] - cb[j])
                if mt: probes[key].append(np.median(mt, axis=0) / K)  # meters per cell
        except Exception: pass
    m_2 = np.median(probes["-2"], axis=0) if probes["-2"] else np.array([0.4, 0.0])
    m_1 = np.median(probes["-1"], axis=0) if probes["-1"] else np.array([0.0, 0.4])
    M = np.array([m_2, m_1]).T                      # cols: cell-roll on dim-2, dim-1 -> (x,y) meters
    Minv = np.linalg.pinv(M)
    print(f"[calib] M=\n{M}\n meters/cell dim-2={m_2}, dim-1={m_1}", flush=True)

    rows = []; t0 = time.time()
    for kk, sc in enumerate(idx):
        try:
            pb0, ps0, gb = run(sc)[:3];
            rl = int(S.to_dev(dataset.collate_batch_test([dataset[int(sc)]]), device)["ego"]["record_len"].sum().item())
            if rl < 3 or pb0 is None or len(pb0) == 0: continue
            f = 0 if args.ego_only else int(rng.integers(0, rl)); cset = [f]
            ap_clean = ap_of(pb0, ps0, gb, eval_utils)
            pbc, psc, _ = run(sc, cset=cset)[:3]; ap_corrupt = ap_of(pbc, psc, gb, eval_utils)
            # solo dets (corrupted)
            Dk = run(sc, keep=f, cset=cset)[0]
            Cons = [run(sc, keep=m, cset=cset)[0] for m in range(rl) if m != f]
            ck = centers(Dk); cc = np.concatenate([centers(c) for c in Cons], 0) if Cons else np.zeros((0, 2))
            # oracle inverse roll (exact) = mechanism ceiling
            dx, dy = _dir_for(f); orc = {f: (-dx * _SHIFT, -dy * (_SHIFT // 2))}
            pbo, pso, _ = run(sc, cset=cset, deshift=orc)[:3]; ap_oracle_deshift = ap_of(pbo, pso, gb, eval_utils)
            # estimated correction: top-K offset candidates; pick the de-shift that best RE-CORROBORATES
            # the flagged agent with the others (GT-free), then +-1 local refine.
            cands = vote_offsets_topk(ck, cc)
            used_fallback = len(cands) == 0
            if used_fallback:
                pbd, psd, _ = run(sc, drop=f, cset=cset)[:3]; ap_corrected = ap_of(pbd, psd, gb, eval_utils)
                cell_err = float("nan")
            else:
                # densest histogram peak (corroboration-max selection tried & HURT sparse faulty-ego: noisy
                # corroboration on few boxes picks a wrong de-shift -> use the geometric densest peak).
                cells = np.round(Minv @ cands[0]).astype(int)
                deshift = {f: (int(cells[0]), int(cells[1]))}
                pbk, psk, _ = run(sc, cset=cset, deshift=deshift)[:3]; ap_corrected = ap_of(pbk, psk, gb, eval_utils)
                true_cells = np.array([dx * _SHIFT, dy * (_SHIFT // 2)])
                cell_err = float(np.linalg.norm(cells - (-true_cells)))
            pbd, psd, _ = run(sc, drop=f, cset=cset)[:3]; ap_drop = ap_of(pbd, psd, gb, eval_utils)
            rows.append({"scene": int(sc), "scenario": meta(sc), "rl": rl, "f": f, "ego_corrupted": int(f == 0),
                         "ap_clean": ap_clean, "ap_corrupt": ap_corrupt, "ap_drop_oracle": ap_drop,
                         "ap_oracle_deshift": ap_oracle_deshift, "ap_corrected": ap_corrected,
                         "used_fallback": int(used_fallback), "cell_err": cell_err,
                         "nbox_k": int(len(ck)), "nbox_cons": int(len(cc))})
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
