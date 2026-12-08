#!/bin/bash
# Fresh 640 subset for fine-tuning (images no model has used), labels scanned on CPU. Usage: sbatch fresh_prepare.sbatch [n]
#SBATCH --job-name=wf-fresh
#SBATCH --partition=short
#SBATCH --cpus-per-task=28
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
source "$HOME/miniforge3/etc/profile.d/conda.sh" && conda activate wildfire
python fresh_prepare.py "$@"
