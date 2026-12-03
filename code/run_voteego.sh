#!/bin/bash
#SBATCH --account=YOUR_GPU_ACCOUNT
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3_2g.20gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=0:50:00
#SBATCH --job-name=voteego
#SBATCH --output=./results_out/voteego-%j.out
#SBATCH --error=./results_out/voteego-%j.err
set -euo pipefail
module load python/3.12 gcc opencv/4.13.0
source /path/to/venv/bin/activate
cd .
python -u extract_correct.py --backbone v2xvit --shift 6 --ego_only 1 --smoke --out_dir ./results_out/voteego_v2xvit
