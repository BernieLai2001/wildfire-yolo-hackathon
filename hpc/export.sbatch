#!/bin/bash
# INT8 export, NMS threshold and submission zip (CPU only). Extra candidates: sbatch export.sbatch name=path@imgsz ...
#SBATCH --job-name=wf-export
#SBATCH --partition=short
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source "$HOME/miniforge3/etc/profile.d/conda.sh" && conda activate wildfire
# Versions of the scoring Docker image; installed once, on the first run
python -c "import onnx, onnxruntime, onnxslim, pycocotools, cv2" 2>/dev/null || \
    pip install -q "onnx==1.23.2" "onnxruntime==1.29.0" onnxslim pycocotools opencv-python-headless \
        "torch==2.7.1" "torchvision==0.22.1" --extra-index-url https://download.pytorch.org/whl/cu126
python export.py "$@"
