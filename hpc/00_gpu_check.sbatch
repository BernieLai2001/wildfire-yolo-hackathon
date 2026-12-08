#!/bin/bash
# Quick test (a few minutes): does PyTorch see and use the GPU on a courses-gpu node?
#SBATCH --job-name=wf-gpucheck
#SBATCH --partition=courses-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=logs/%x-%j.out
source "$HOME/miniforge3/etc/profile.d/conda.sh" && conda activate wildfire
nvidia-smi
python - <<'PY'
import os, torch
print("CUDA available:", torch.cuda.is_available(), "| GPU:", torch.cuda.get_device_name(0))
print("GPU architectures in this PyTorch build:", torch.cuda.get_arch_list())
assert {"sm_60", "sm_70"} <= set(torch.cuda.get_arch_list()), "this PyTorch build lacks P100/V100 support"
x = torch.randn(64, 3, 640, 640, device="cuda")
conv = torch.nn.Conv2d(3, 16, 3).cuda()
with torch.autocast("cuda"):
    y = conv(x)
torch.cuda.synchronize()
print("conv OK:", tuple(y.shape), "| CPUs given to this job:", os.environ.get("SLURM_CPUS_PER_TASK"))
PY
