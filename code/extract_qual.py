#!/usr/bin/env python3
"""Dump qualitative BEV boxes for the paper's qualitative figure. For a few faulty-EGO scenes on V2X-Sim:
gt boxes, clean fused, corrupt fused, per-agent SOLO detections (with ego corrupted), and phase-corrected fused.
Everything saved as one npz per scene (box corners [N,8,3] float32) for local matplotlib rendering."""
import argparse, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, ".")
import sweep_C_leverage as S

_KEEP = None; _DROP = None; _CORRUPT_SET = (); _DESHIFT = {}; _SHIFT = 6; _SCENE_SEED = 0
_CAPTURE = False; _CAP = {}
_DIRS = [(1, 0), (0, 1), (1, 1), (1, -1), (-1, 0), (0, -1), (-1, 1), (-1, -1)]


def _dir_for(idx): return _DIRS[(int(_SCENE_SEED) * 131 + int(idx) * 17) % len(_DIRS)]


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


def install_v2xvit():
    from opencood.models.fuse_modules.fusion_in_one import V2XViTFusion
    ov = V2XViTFusion.forward
    def patched(self, x, record_len, aff):
        x = _apply(x)
        if _KEEP is not None:
            x2, rl2 = _keep_only(x, record_len); B = aff.shape[0]
            a2 = torch.stack([aff[b, _KEEP, _KEEP] for b in range(B)]).view(B, 1, 1, *aff.shape[3:])
            return ov(self, x2, rl2, a2)
        return ov(self, x, record_len, aff)
    V2XViTFusion.forward = patched


def to_np(b):
    if b is None: return np.zeros((0, 8, 3), np.float32)
    a = b.detach().cpu().numpy() if torch.is_tensor(b) else np.asarray(b)
    return a.astype(np.float32)


def emap(f): return f.pow(2).sum(0).sqrt()


def phase_corr_shift(a, b):
    A = torch.fft.fft2(a); B = torch.fft.fft2(b)
    R = A * torch.conj(B); R = R / (R.abs() + 1e-8)
    r = torch.fft.ifft2(R).real
    pk = torch.argmax(r).item(); H, W = r.shape
    sh = pk // W; sw = pk % W
    if sh > H // 2: sh -= H
    if sw > W // 2: sw -= W
    return -int(sh), -int(sw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", required=True); ap.add_argument("--n_scenes", type=int, default=12)
    ap.add_argument("--shift", type=int, default=6)
    ap.add_argument("--model_dir", default="/path/to/CoAlign/opencood/logs/v2xsim_point_pillar_lidar_v2xvit_withnoise_2026_06_18_00_47_17")
    ap.add_argument("--val_pkl", default="/path/to/CoAlign/dataset/v2xsim2_info/v2xsim_infos_val.pkl")
    args = ap.parse_args()
    global _KEEP, _CORRUPT_SET, _DESHIFT, _SHIFT, _SCENE_SEED, _CAPTURE
    _SHIFT = args.shift
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    model, dataset, _ = S.build_v2xvit(args.model_dir, args.val_pkl, device); install_v2xvit()

    def run(sc, keep=None, cset=(), deshift={}, capture=False):
        global _KEEP, _CORRUPT_SET, _DESHIFT, _SCENE_SEED, _CAPTURE
        _KEEP, _CORRUPT_SET, _DESHIFT, _SCENE_SEED, _CAPTURE = keep, tuple(cset), dict(deshift), int(sc), capture
        b = S.to_dev(dataset.collate_batch_test([dataset[int(sc)]]), device)
        with torch.no_grad(): out = model(b["ego"])
        pb, ps, gb = dataset.post_process(b, {"ego": out})
        rl = int(b["ego"]["record_len"].sum().item())
        return pb, ps, gb, rl

    saved = 0
    for sc in range(0, len(dataset), 7):
        if saved >= args.n_scenes: break
        try:
            pb0, ps0, gb, rl = run(sc)
            if rl < 3 or pb0 is None or len(pb0) == 0 or gb is None or len(gb) < 5: continue
            f = 0                                                # faulty EGO
            _CAP.clear()
            pbc, psc, _, _ = run(sc, cset=[f], capture=True)
            xf = _CAP.get('x')
            solo = [run(sc, keep=k, cset=[f])[0] for k in range(rl)]
            # phase-correlation correction
            mf = emap(xf[f]); oth = torch.stack([emap(xf[m]) for m in range(rl) if m != f], 0).mean(0)
            est = phase_corr_shift(mf, oth)
            pbk, _, _, _ = run(sc, cset=[f], deshift={f: (int(est[0]), int(est[1]))})
            np.savez_compressed(out_dir / f"scene_{int(sc):04d}.npz",
                                gt=to_np(gb), clean=to_np(pb0), corrupt=to_np(pbc), corrected=to_np(pbk),
                                rl=np.int32(rl), fault=np.int32(f),
                                **{f"solo_{k}": to_np(solo[k]) for k in range(rl)})
            saved += 1
            print(f"[saved] scene {sc} rl={rl} gt={len(gb)} clean={len(pb0)} corrupt={0 if pbc is None else len(pbc)}", flush=True)
        except Exception as e:
            print(f"[warn] {sc}: {type(e).__name__}: {e}", flush=True)
    print(f"[done] {saved} scenes -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
