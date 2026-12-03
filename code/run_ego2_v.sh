#!/bin/bash
#SBATCH --account=YOUR_GPU_ACCOUNT
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3_1g.10gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=0:50:00
#SBATCH --array=0-3
#SBATCH --job-name=ego2_v
#SBATCH --output=./results_out/ego2_v-%A_%a.out
#SBATCH --error=./results_out/ego2_v-%A_%a.err
set -euo pipefail
module load python/3.12 gcc opencv/4.13.0
source /path/to/venv/bin/activate
cd .
python -u extract_consensus_ego.py --backbone v2xvit --shift 6 --n_corrupt 2 --include_ego 1 --task_id ${SLURM_ARRAY_TASK_ID} --num_tasks 4 --out_dir ./results_out/ego2_v2xvit
