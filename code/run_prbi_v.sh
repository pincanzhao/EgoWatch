#!/bin/bash
#SBATCH --account=YOUR_GPU_ACCOUNT
#SBATCH --gres=gpu:nvidia_h100_80gb_hbm3_2g.20gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=0:50:00
#SBATCH --job-name=prbi_v
#SBATCH --output=./results_out/prbi_v-%j.out
#SBATCH --error=./results_out/prbi_v-%j.err
set -euo pipefail
module load python/3.12 gcc opencv/4.13.0
source /path/to/venv/bin/activate
cd .
python -u extract_prbi.py --backbone v2xvit --mode varying --twin 3 --stride 8 --out_dir ./results_out/prbi_varying_v2xvit
