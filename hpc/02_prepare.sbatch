#!/bin/bash
# Rewrite every image at the training size onto /scratch (one-time per image size; about an hour with 28 cores).
#SBATCH --job-name=wf-prepare
#SBATCH --partition=short
#SBATCH --cpus-per-task=28
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
source "$HOME/miniforge3/etc/profile.d/conda.sh" && conda activate wildfire
python prepare.py
