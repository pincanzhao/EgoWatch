#!/bin/bash
#SBATCH --account=YOUR_GPU_ACCOUNT
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3_2g.20gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=0:40:00
#SBATCH --job-name=dairco
#SBATCH --output=./results_out/dairco-%j.out
#SBATCH --error=./results_out/dairco-%j.err
set -euo pipefail
module load python/3.12 gcc opencv/4.13.0
source /path/to/venv/bin/activate
cd /path/to/CoAlign
python -u ./extract_consensus_ego.py --backbone v2xvit --shift 6 --n_corrupt 1 --min_agents 2 --include_ego 1   --model_dir /path/to/CoAlign/opencood/logs/dairv2x_point_pillar_lidar_v2xvit_withnoise_2026_06_20_15_24_21   --val_pkl /path/to/CoAlign/dataset/my_dair_v2x/v2x_c/cooperative-vehicle-infrastructure/val.json   --out_dir ./results_out/dair_corrupt
