#!/bin/bash
# Demo images for the presentation (CPU only). Usage: sbatch demo.sbatch [submission folder] [n images]
#SBATCH --job-name=wf-demo
#SBATCH --partition=short
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source "$HOME/miniforge3/etc/profile.d/conda.sh" && conda activate wildfire
python demo.py "$@"
