#!/bin/bash
# One GPU job per variant of tune_config.json, all submitted at once (they run side by side when GPUs are free).
# All variants:      sbatch tune_array.sbatch
# Only some of them: sbatch --array=0,2 tune_array.sbatch   (numbers = position in this list, from 0)
#SBATCH --job-name=wf-tune
#SBATCH --partition=courses-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=7
#SBATCH --mem=48G
#SBATCH --time=1-00:00:00
#SBATCH --array=0-5
#SBATCH --output=logs/%x-%a-%A.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
VARIANTS=(base wide img960 aug_base aug_flipud aug_scale)
V=${VARIANTS[$SLURM_ARRAY_TASK_ID]}
source "$HOME/miniforge3/etc/profile.d/conda.sh" && conda activate wildfire
python tune_train.py "$V"
