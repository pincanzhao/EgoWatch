#!/bin/bash
#SBATCH --account=YOUR_GPU_ACCOUNT
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3_1g.10gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=0:50:00
#SBATCH --array=0-3
#SBATCH --job-name=pmv
#SBATCH --output=./results_out/pmv-%A_%a.out
#SBATCH --error=./results_out/pmv-%A_%a.err
set -euo pipefail
module load python/3.12 gcc opencv/4.13.0
source /path/to/venv/bin/activate
cd .
python -u extract_pasac.py --backbone v2xvit --shift 6 --task_id ${SLURM_ARRAY_TASK_ID} --num_tasks 4 --out_dir ./results_out/pm_v2xvit
