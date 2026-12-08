#!/bin/bash
# Score all finished variants (tune_array.sbatch) and print the verdicts; can be run again any time.
#SBATCH --job-name=wf-compare
#SBATCH --partition=courses-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=7
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source "$HOME/miniforge3/etc/profile.d/conda.sh" && conda activate wildfire
python tune_compare.py
