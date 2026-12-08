#!/bin/bash
# Flip test-time augmentation check for an exported INT8 model (CPU only). Usage: sbatch tta_eval.sbatch [candidate]
#SBATCH --job-name=wf-tta
#SBATCH --partition=short
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source "$HOME/miniforge3/etc/profile.d/conda.sh" && conda activate wildfire
python tta_eval.py "$@"
