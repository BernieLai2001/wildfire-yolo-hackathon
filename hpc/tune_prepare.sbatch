#!/bin/bash
# Experiment subset at every image size used by tune_config.json (needs 01_download.sbatch first; about 10-20 min).
#SBATCH --job-name=wf-tuneprep
#SBATCH --partition=short
#SBATCH --cpus-per-task=28
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
source "$HOME/miniforge3/etc/profile.d/conda.sh" && conda activate wildfire
python tune_prepare.py
