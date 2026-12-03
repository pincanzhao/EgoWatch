# EgoWatch: Anchor-Free Detection and Repair of a Faulty Ego Agent in Collaborative Perception

**AAAI 2027** · Pincan Zhao (Western University) · Xinrui Zhang (Lakehead University) · Yili Tang (Western University, Université de Sherbrooke)

EgoWatch is a training-free reliability monitor for intermediate-fusion collaborative
perception. It runs the deployed frozen fusion model on one agent at a time, recovers the
detections each agent would report alone, and flags the agent, including the ego, whose
detections its peers do not confirm. A split-conformal threshold bounds the clean-scene
false-alarm rate, and a repair step removes a flagged collaborator or de-shifts a flagged
ego by phase correlation instead of deleting the main sensor.

## Reproduce every number in the paper (no GPU needed)

```
pip install numpy
python3 reproduce_paper_numbers.py
```

This recomputes the values in the paper's tables from the released per-scene results in
`results/`, printing each recomputed value next to the published value. It needs only
numpy and finishes in seconds. `analysis/make_figures.py` regenerates the result figures
(needs matplotlib).

## Layout

```
reproduce_paper_numbers.py   one-command reproduction of the reported numbers
analysis/                    figure and statistics scripts
code/                        extraction code that produced results/ (GPU stage)
  extract_consensus_ego.py     EgoWatch scoring + ego-anchored baselines
  extract_pasac.py             PASAC and MADE baselines on the same frozen models
  extract_prbi.py              preceding-frame (temporal) baseline protocol
  extract_correct.py           repair by box-offset voting (ablation)
  extract_correct_xcorr.py     repair by phase correlation
  extract_dropref.py           ego-removal with the warp target pinned to the ego frame
  extract_pose.py              real SE(2) pose-fault injection
  extract_posefix.py           SE(2) full-set analysis: localization, de-shift, box-matching repair
  extract_qual.py              qualitative BEV dumps
  run_*.sh                     SLURM job scripts for every experiment
configs/                     training configs of the frozen checkpoints
results/                     per-scene outputs behind every table and figure
```

## Note on the ego-removal row (corrected at camera-ready)

In the originally submitted supplement, removing the ego under the V2X-Sim configuration
(`proj_first: false`) silently re-referenced the fusion to the first remaining agent, so
the removal baseline was evaluated in the wrong coordinate frame and read 0.00. We thank
an anonymous AAAI reviewer for catching this. `code/extract_dropref.py` re-runs removal
with the warp target pinned to the original ego frame; the corrected removal AP is 0.30
(per-scene outputs in `results/dropref_v2xsim/`). The paper's conclusion is unchanged:
de-shift repair (0.40) beats removal (0.30), with an oracle ceiling of 0.89.

## Rerunning the GPU stage

The extraction scripts run on top of the public CoAlign (https://github.com/yifanlu0227/CoAlign)
and OpenCOOD (https://github.com/DerrickXuNu/OpenCOOD) codebases with frozen
PointPillars-based checkpoints for V2X-ViT (V2X-Sim, DAIR-V2X) and Where2comm (OPV2V),
trained with the standard configs in `configs/`. Datasets are public. Edit the
`/path/to/...` placeholders in `code/run_*.sh`, then submit with `sbatch`. Fault injection
is seeded, so reruns are reproducible. Every experiment is inference only; a single modern
GPU processes each dataset pass in well under an hour.

## Citation

```bibtex
@inproceedings{zhao2027egowatch,
  title     = {EgoWatch: Anchor-Free Detection and Repair of a Faulty Ego Agent in Collaborative Perception},
  author    = {Zhao, Pincan and Zhang, Xinrui and Tang, Yili},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  address   = {Montr{\'e}al, Canada},
  month     = {February},
  year      = {2027}
}
```

## License

MIT. See `LICENSE`.
