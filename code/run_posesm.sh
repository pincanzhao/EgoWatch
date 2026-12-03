#!/bin/bash
#SBATCH --account=YOUR_GPU_ACCOUNT
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3_2g.20gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=0:40:00
#SBATCH --job-name=posesm
#SBATCH --output=./results_out/posesm-%j.out
#SBATCH --error=./results_out/posesm-%j.err
set -euo pipefail
module load python/3.12 gcc opencv/4.13.0
source /path/to/venv/bin/activate
cd .
python -u extract_pose.py --pos_std 3.0 --rot_std 5.0 --smoke --out_dir ./results_out/posesm_v2xvit
