#!/bin/bash
#SBATCH --account=YOUR_GPU_ACCOUNT
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3_1g.10gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=2:00:00
#SBATCH --array=0-5
#SBATCH --job-name=pmw
#SBATCH --output=./results_out/pmw-%A_%a.out
#SBATCH --error=./results_out/pmw-%A_%a.err
set -euo pipefail
module load python/3.12 gcc opencv/4.13.0
source /path/to/venv/bin/activate
cd .
python -u extract_pasac.py --backbone w2c --shift 6 --task_id ${SLURM_ARRAY_TASK_ID} --num_tasks 6 --out_dir ./results_out/pm_w2c
