#!/bin/bash
#SBATCH --account=YOUR_GPU_ACCOUNT
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3_1g.10gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=0:30:00
#SBATCH --job-name=egosm_v
#SBATCH --output=./results_out/egosm_v2xvit-%j.out
#SBATCH --error=./results_out/egosm_v2xvit-%j.err
set -euo pipefail
module load python/3.12 gcc opencv/4.13.0
source /path/to/venv/bin/activate
cd .
python -u extract_consensus_ego.py --backbone v2xvit --shift 6 --n_corrupt 1 --include_ego 1 --smoke --out_dir ./results_out/egosm_v2xvit
