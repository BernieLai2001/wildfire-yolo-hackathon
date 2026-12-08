#!/bin/bash
# Full-scale training on one GPU of courses-gpu. Each job runs up to 24 h, stops cleanly before the limit, and submits
# the next job, which continues from resume.pt. The chain ends when training is finished (or a job made no progress).
#SBATCH --job-name=wf-train
#SBATCH --partition=courses-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=14
#SBATCH --mem=96G
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/%x-%j.out
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
source "$HOME/miniforge3/etc/profile.d/conda.sh" && conda activate wildfire
python train.py
code=$?
RUN=$(python -c "import json; print(json.load(open('config.json'))['run_name'])")
STATUS="$HOME/wildfire_runs_hpc/${RUN}_status.json"
if [ $code -eq 0 ] && [ -f "$STATUS" ] && python -c "import json,sys; s=json.load(open('$STATUS')); sys.exit(0 if (not s['finished'] and s.get('progressed')) else 1)"; then
    echo "Not finished yet: submitting the next job"
    sbatch 03_train.sbatch
elif [ $code -ne 0 ]; then
    echo "train.py failed (exit code $code): no further job submitted. Read this log, fix, then sbatch 03_train.sbatch again."
else
    echo "Training finished, or no progress was made: no further job submitted."
fi
