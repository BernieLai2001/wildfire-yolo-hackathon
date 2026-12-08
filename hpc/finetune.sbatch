#!/bin/bash
# Fine-tune a finished model. Usage: sbatch finetune.sbatch [epochs] [hours] [src=...] [data=...] [name=...] [lr0=...]
#SBATCH --job-name=wf-finetune
#SBATCH --partition=courses-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=14
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source "$HOME/miniforge3/etc/profile.d/conda.sh" && conda activate wildfire
python finetune.py "$@"
