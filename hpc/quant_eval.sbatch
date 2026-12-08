#!/bin/bash
# Other INT8 calibration settings for exported models (CPU only). Usage: sbatch quant_eval.sbatch [candidate ...]
#SBATCH --job-name=wf-quant
#SBATCH --partition=short
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source "$HOME/miniforge3/etc/profile.d/conda.sh" && conda activate wildfire
python quant_eval.py "$@"
