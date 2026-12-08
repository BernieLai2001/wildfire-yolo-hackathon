#!/bin/bash
# One-time setup: a private Python environment in your home folder.
# Run it on a compute node, not the login node (the login node kills processes that use much memory):
#   srun -p short --cpus-per-task=4 --mem=16G --time=01:00:00 --pty /bin/bash
#   cd ~/wildfire_hpc && bash setup_env.sh        (about 10-20 minutes; safe to run again)
set -euo pipefail
CONDA_DIR="$HOME/miniforge3"
ENV="wildfire"

if [ ! -x "$CONDA_DIR/bin/conda" ]; then
    echo "== Installing Miniforge (a small conda) into $CONDA_DIR"
    curl -fsSL -o /tmp/miniforge_$USER.sh \
        "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh"
    bash /tmp/miniforge_$USER.sh -b -p "$CONDA_DIR"
    rm -f /tmp/miniforge_$USER.sh
fi
source "$CONDA_DIR/etc/profile.d/conda.sh"

if ! conda env list | grep -q "^$ENV "; then
    echo "== Creating the environment '$ENV' (Python 3.11)"
    conda create -y -n "$ENV" python=3.11
fi
conda activate "$ENV"

# The cluster's GPUs are P100 (compute capability 6.0) and V100 (7.0). PyTorch builds for CUDA 13 no longer
# support them, so a CUDA 12.6 build is pinned; it still includes these GPUs.
echo "== Installing PyTorch (CUDA 12.6 build), Ultralytics and the Kaggle client"
pip install -q "torch==2.7.1" "torchvision==0.22.1" --index-url https://download.pytorch.org/whl/cu126
# torch is named again so pip keeps this build instead of "upgrading" it to one without P100/V100 support
pip install -q ultralytics kaggle six pandas pyyaml tqdm pillow "torch==2.7.1" "torchvision==0.22.1" \
    --extra-index-url https://download.pytorch.org/whl/cu126
python - <<'PY'
import torch, ultralytics
print("torch", torch.__version__, "| CUDA build", torch.version.cuda)
print("ultralytics", ultralytics.__version__)
# The GPU architectures can only be listed on a node with a GPU: 00_gpu_check.sbatch checks them.
PY
mkdir -p "$HOME/wildfire_hpc/logs"
echo "== Done. Next: put your Kaggle token in ~/.kaggle/kaggle.json (see README), then: sbatch 00_gpu_check.sbatch"
