#!/usr/bin/env python3
"""Cross-agent agreement extraction for AAAI gates A & B (V2X-ViT / V2X-Sim).
ONE row per FUSED detection. Reuses sweep_C_leverage's model build + STTF L=1 guard.

Per scene:
  FULL  : native fusion -> fused detections {box, score}; match to GT (correct@0.7/0.5).
  LOO_j : drop collaborator j (j=1..N-1), keep ego+others, fuse -> detections.
          For each FULL detection, does it PERSIST (IoU>=0.7 match) in LOO_j?
Per-detection features (all ego-frame, cheap, no GT leakage into the trigger feats):
  fused_score, dist, near_field, n_collab, corrob_count (#LOO sets it persists in),
  frac_persist, min_loo_score (lowest matched score across LOO), score_drop_max.
Label: correct_70 / correct_50 (matched to GT).
GATE A asks: does {score + corroboration} predict correctness beyond {score} alone, cross-scenario?
GATE B uses the same data: a detection that vanishes when one agent drops is agent-fragile.
"""
import argparse, json, os, pickle, sys, time
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, ".")
import sweep_C_leverage as S   # build_v2xvit, install_sttf_guard, to_dev, matched_nearfield helpers

_MODE = "full"          # "full" | "loo"
_LOO_DROP = None        # collaborator index to drop (1-based within each sample) when _MODE=="loo"
_v2xvit_orig = None


def install_loo_patch():
    """Patch V2XViTFusion.forward: full = original; loo = drop one collaborator token."""
    global _v2xvit_orig
    from opencood.models.fuse_modules.fusion_in_one import V2XViTFusion
    if _v2xvit_orig is None:
        _v2xvit_orig = V2XViTFusion.forward

    def patched(self, x, record_len, normalized_affine_matrix):
        if _MODE == "full" or _LOO_DROP is None:
            return _v2xvit_orig(self, x, record_len, normalized_affine_matrix)
        # loo: rebuild x / record_len / affine dropping collaborator _LOO_DROP per sample
        new_x, keep_idx, offset = [], [], 0
        rl_new = []
        for n in record_len:
            n = int(n)
            idxs = [i for i in range(n) if i != _LOO_DROP]   # keep ego(0)+others, drop j
            for i in idxs:
                new_x.append(x[offset + i:offset + i + 1])
            keep_idx.append(idxs)
            rl_new.append(len(idxs))
            offset += n
        x2 = torch.cat(new_x, dim=0)
        rl2 = torch.tensor(rl_new, device=record_len.device, dtype=record_len.dtype)
        # slice affine to kept indices (square L'xL') per sample
        B = normalized_affine_matrix.shape[0]
        Lp = max(rl_new)
        aff2 = torch.zeros((B, Lp, Lp) + tuple(normalized_affine_matrix.shape[3:]),
                           device=normalized_affine_matrix.device, dtype=normalized_affine_matrix.dtype)
        for b in range(B):
            idxs = keep_idx[b]
            for a, ia in enumerate(idxs):
                for c, ic in enumerate(idxs):
                    aff2[b, a, c] = normalized_affine_matrix[b, ia, ic]
        return _v2xvit_orig(self, x2, rl2, aff2)

    V2XViTFusion.forward = patched


def boxes_scores_gt(out, batch, dataset):
    pb, ps, gb = dataset.post_process(batch, {"ego": out})
    return pb, ps, gb


def to_np(x):
    from opencood.utils import common_utils
    return None if x is None else common_utils.torch_tensor_to_numpy(x)


def match_a_to_b(boxes_a, boxes_b, iou_thr=0.7):
    """For each box in a, best IoU to any box in b; return matched bool + matched index."""
    from opencood.utils import common_utils
    na = 0 if boxes_a is None else len(boxes_a)
    out = np.zeros(na, dtype=bool); mid = -np.ones(na, dtype=int)
    if na == 0 or boxes_b is None or len(boxes_b) == 0:
        return out, mid
    pa = list(common_utils.convert_format(to_np(boxes_a)))
    pb = list(common_utils.convert_format(to_np(boxes_b)))
    for i in range(na):
        ious = np.asarray(common_utils.compute_iou(pa[i], pb))
        if ious.size and ious.max() >= iou_thr:
            out[i] = True; mid[i] = int(ious.argmax())
    return out, mid


def centers_dist(boxes):
    b = to_np(boxes); n = b.shape[0]; last = b.shape[-1]
    c = b.reshape(n, -1, last).mean(axis=1)
    return np.linalg.norm(c[:, :2], axis=1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model_dir", default="/path/to/CoAlign/opencood/logs/v2xsim_point_pillar_lidar_v2xvit_withnoise_2026_06_18_00_47_17")
    p.add_argument("--val_pkl", default="/path/to/CoAlign/dataset/v2xsim2_info/v2xsim_infos_val.pkl")
    p.add_argument("--out_dir", default="./results_out/xagree_v2xvit")
    p.add_argument("--task_id", type=int, default=0)
    p.add_argument("--num_tasks", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"task_{args.task_id:03d}_of_{args.num_tasks:03d}.jsonl"

    model, dataset, lidar_range = S.build_v2xvit(args.model_dir, args.val_pkl, device)
    install_loo_patch()
    val = pickle.load(open(args.val_pkl, "rb"))
    n_total = len(dataset)
    idx = list(range(n_total))[args.task_id::args.num_tasks]
    if args.smoke: idx = idx[:20]
    print(f"[setup] n_total={n_total} mine={len(idx)} lidar_range={lidar_range}", flush=True)

    def fused_dets(sc, mode, drop=None):
        global _MODE, _LOO_DROP
        _MODE = mode; _LOO_DROP = drop
        sample = dataset[int(sc)]
        batch = S.to_dev(dataset.collate_batch_test([sample]), device)
        with torch.no_grad():
            out = model(batch["ego"])
        pb, ps, gb = dataset.post_process(batch, {"ego": out})
        rl = int(batch["ego"]["record_len"].sum().item())
        return pb, ps, gb, rl

    rows = []; t0 = time.time()
    for k, sc in enumerate(idx):
        try:
            scen = S.scenario_id_v2xvit(val[int(sc)])
            agent_num = int(val[int(sc)]["agent_num"])
            fb, fsc, gb, rl = fused_dets(sc, "full")
            if fb is None or len(fb) == 0:
                continue
            nfull = len(fb)
            corr70, _ = match_a_to_b(fb, gb, 0.7)   # correct vs GT
            corr50, _ = match_a_to_b(fb, gb, 0.5)
            dist = centers_dist(fb)
            sc_np = to_np(fsc).astype(float).reshape(-1)
            n_collab = rl - 1
            # LOO over collaborators (token indices 1..rl-1)
            persist = np.zeros(nfull, dtype=int)
            loo_match_score = np.full(nfull, np.nan)
            n_loo = 0
            for j in range(1, max(rl, 1)):
                try:
                    lb, lsc, _, _ = fused_dets(sc, "loo", drop=j)
                except Exception:
                    continue
                n_loo += 1
                m, mid = match_a_to_b(fb, lb, 0.7)
                persist += m.astype(int)
                if lb is not None and len(lb) > 0:
                    lsc_np = to_np(lsc).astype(float).reshape(-1)
                    for i in range(nfull):
                        if m[i] and mid[i] >= 0:
                            v = lsc_np[mid[i]]
                            loo_match_score[i] = v if np.isnan(loo_match_score[i]) else min(loo_match_score[i], v)
            for i in range(nfull):
                rows.append({
                    "scene": int(sc), "scenario": scen, "agent_num": agent_num, "n_collab": int(n_collab),
                    "det_idx": int(i), "fused_score": float(sc_np[i]), "dist": float(dist[i]),
                    "near_field": int(dist[i] <= 20.0), "n_loo": int(n_loo),
                    "corrob_count": int(persist[i]),
                    "frac_persist": float(persist[i] / n_loo) if n_loo > 0 else float("nan"),
                    "min_loo_score": (float(loo_match_score[i]) if not np.isnan(loo_match_score[i]) else float("nan")),
                    "score_drop_max": (float(sc_np[i] - loo_match_score[i]) if not np.isnan(loo_match_score[i]) else float("nan")),
                    "correct_70": int(corr70[i]), "correct_50": int(corr50[i]),
                })
        except Exception as e:
            print(f"[warn] scene {sc}: {type(e).__name__}: {e}", flush=True)
        if (k + 1) % 25 == 0:
            el = time.time() - t0
            print(f"[progress] {k+1}/{len(idx)} {(k+1)/max(el,1e-6):.2f} scene/s rows={len(rows)}", flush=True)
            with out_path.open("w") as f:
                for r in rows: f.write(json.dumps(r) + "\n")
    with out_path.open("w") as f:
        for r in rows: f.write(json.dumps(r) + "\n")
    print(f"[done] {len(rows)} detection-rows from {len(idx)} scenes in {(time.time()-t0)/60:.1f} min -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
