# Full-scale training on the Northeastern Explorer cluster

These scripts train the final model on all organizer images on one GPU of the `courses-gpu` partition. Jobs run on the cluster in the background, so your computer can be off. Each job runs for up to 24 hours, stops cleanly before its limit and submits the next job, which continues from the same epoch.

| File | What it does | Where it runs | Time |
|---|---|---|---|
| `setup_env.sh` | Installs a private Python environment: Miniforge, PyTorch built for CUDA 12.6 (which still supports the P100 and V100 GPUs), and Ultralytics | login node, once | 10–20 min |
| `00_gpu_check.sbatch` | Checks that PyTorch can use the GPU | courses-gpu | a few minutes |
| `01_download.sbatch` | Downloads the four private organizer datasets from Kaggle to `/scratch/$USER/wildfire/raw` (about 57 GB) | short (CPU) | about 1–3 h |
| `02_prepare.sbatch` → `prepare.py` | Rewrites every image at the training size (`imgsz`) in `/scratch/$USER/wildfire/data_<imgsz>_c<classes>` and writes the `data.yaml` files | short (CPU, 28 cores) | about 1 h |
| `03_train.sbatch` → `train.py` | Trains, or continues from `resume.pt`, and submits the next job until training is finished; the last job validates on all organizer validation images | courses-gpu (1 GPU, 14 CPU cores) | 24 h per job |
| `export.sbatch` → `export.py` | INT8 export, NMS threshold and `submission.zip` (see below) | short (CPU, 4 cores) | 1–2 h |
| `config.json` | All settings (model, image size, epochs, augmentation…) | | |

`lib/` holds copies of the notebook helpers (`notebooks/build/exp_lib.py`, `tune_lib.py`, `kaggle_lib.py`), so the cluster runs exactly the same code as the notebooks.

Results go to your home folder, `~/wildfire_runs_hpc/<run_name>/` (`weights/best.pt`, `results.csv`, `final_metrics.json`), because `/scratch` may be cleaned up after a while. Logs are in `~/wildfire_hpc/logs/`.

## Steps

All commands are typed into the web terminal: OnDemand → **Clusters → Explorer Shell Access**.

**1. Upload the scripts.** OnDemand → **Files → Home Directory** → **Upload**, choose `wildfire_hpc.zip`. Then in the terminal:

```bash
cd ~ && unzip -o wildfire_hpc.zip && cd ~/wildfire_hpc && ls
```

**2. Install the environment** (once). Do this on a compute node, because the login node kills programs that use a lot of memory. First request an interactive session; it may wait a minute for a free node:

```bash
srun -p short --cpus-per-task=4 --mem=16G --time=01:00:00 --pty /bin/bash
```

Then run the setup:

```bash
cd ~/wildfire_hpc && bash setup_env.sh
```

Type `exit` afterwards to leave the compute node.

It ends with a line listing the GPU architectures, which must include `sm_60` and `sm_70`.

**3. Kaggle token** (once). On kaggle.com: **Settings → API → Create New Token**, which downloads `kaggle.json`. In OnDemand **Files → Home Directory**, turn on **Show Dotfiles**, create a folder `.kaggle` if there is none, open it and **Upload** `kaggle.json`. The token is a password: do not paste it anywhere else.

**4. GPU check:**

```bash
cd ~/wildfire_hpc && sbatch 00_gpu_check.sbatch
```

`squeue -u $USER` shows the job, which is waiting (PD) or running (R). When it is gone, read the log with `cat logs/wf-gpucheck-*.out`; it should end with `conv OK`.

**5. Download, then prepare:**

```bash
cd ~/wildfire_hpc && sbatch 01_download.sbatch
```

When it has finished (`tail logs/wf-download-*.out` shows `All done`):

```bash
cd ~/wildfire_hpc && sbatch 02_prepare.sbatch
```

**6. Train.** First check `config.json` against the decisions of notebooks 03–04. The settings are fixed once training has started.

```bash
cd ~/wildfire_hpc && sbatch 03_train.sbatch
```

To follow progress, use `squeue -u $USER` and `tail -n 30 logs/wf-train-*.out`. The first job prints how long one epoch takes and how many GPU hours are left. To stop the chain, run `scancel -u $USER`; a later `sbatch 03_train.sbatch` continues from `resume.pt`.

## Experiment 3 on the cluster (the training tests of notebook 04)

`tune_config.json` lists the variants: `base` (the reference, retrained here), `wide`, `img960`, `aug_base`, `aug_flipud` and `aug_scale`, with their settings.
- All of them use the same 5% subset of the organizer training images and the same 3000 validation images (saved in `/scratch/$USER/wildfire/tune_pick_*.json`).
- Each variant is compared only with its reference on this cluster: `wide` and `img960` with `base`, the augmentation variants with `aug_base`.
- The external-data question stays with notebook 03. Width, image size and augmentation are tested on organizer data only.
- Set `noise_points` to the value in `wildfire_runs/noise.json` on Drive (the seed noise from notebook 02).

| File | What it does |
|---|---|
| `tune_prepare.sbatch` → `tune_prepare.py` | Builds the subset at every image size used (640, 960); needs `01_download.sbatch` first; about 10–20 min |
| `tune_array.sbatch` → `tune_train.py` | Submits one GPU job per variant at once; they run side by side whenever GPUs are free. An interrupted variant continues from `last.pt` when submitted again; a finished one is skipped |
| `tune_compare.sbatch` → `tune_compare.py` | Scores the finished variants and prints each verdict (real difference / no real difference / unclear). Also runs the input-size check (base model at 640 / 800 / 960). Can be run again at any time |

```bash
cd ~/wildfire_hpc && sbatch tune_prepare.sbatch
```

Once that has finished:

```bash
cd ~/wildfire_hpc && sbatch tune_array.sbatch
```

To submit only some variants, list their positions (0 = base … 5 = aug_scale), for example `sbatch --array=0,1 tune_array.sbatch`. When the variants have finished (`squeue -u $USER` is empty):

```bash
cd ~/wildfire_hpc && sbatch tune_compare.sbatch
```

The verdicts are in `logs/wf-compare-*.out`, and the tables in `~/wildfire_runs_hpc/tuning/results.csv` and `size_check.csv`. The INT8 export, the NMS threshold and the submission zip also run on the cluster: see the next section.

## INT8 export and submission zip (sections 6–8 of notebook 04)

`export.sbatch` → `export.py` runs on a CPU node (no GPU needed) and takes about 1–2 hours:
1. Exports each candidate to ONNX, cuts off the box decoding (`predict.py` does it), and quantizes the weights to INT8, calibrated on 300 training images.
2. Scores the FP32 and the INT8 model with the submission's own `predict.py` on the 3000 validation images at their original resolution, with pycocotools, like the server. ONNX Runtime uses 2 threads, like the server.
3. Tries NMS IoU thresholds 0.5–0.8 on the best INT8 model under the size limit.
4. Writes `submission/` and `submission.zip`, and runs the starting kit's `check_submission.py` on 200 validation images.

The candidates are the full-scale model (`~/wildfire_runs_hpc/<run_name>/weights/best.pt`) if it exists, otherwise the finished tuning variants `base`, `wide` and `img960`. Running it after the tuning gives an early test submission (size and speed on the server). Others can be named: `sbatch export.sbatch name=path@imgsz`. The first run installs onnx, onnxruntime and pycocotools in the versions of the scoring image.

```bash
cd ~/wildfire_hpc && sbatch export.sbatch
```

Results are in `~/wildfire_runs_hpc/export/`: `int8_results.csv`, `nms_iou.csv`, `summary.json` and `submission.zip`. Download `submission.zip` with OnDemand **Files** and upload it under **My Submissions**. A candidate that is already in `int8_results.csv` is not redone; to redo all, delete that folder first.

## Fine-tuning after the main run

`finetune.sbatch` → `finetune.py` trains the finished model (`~/wildfire_runs_hpc/<run_name>/weights/best.pt`) for a few more epochs on the 40% of the training images the main run did not use (`train_rest40.txt`), with SGD at a small learning rate (0.002) and no warm-up. The result is `~/wildfire_runs_hpc/<run_name>_ft/weights/best.pt`; the original model is kept, and `export.py` scores both.

```bash
cd ~/wildfire_hpc && sbatch finetune.sbatch 3 4
```

The two numbers are the epochs (default 3) and the latest stop in hours (default 4). The job stops cleanly after the last epoch that fits.

## If something goes wrong

- **A job was killed at its time limit** (log ends without "submitting the next job"). `resume.pt` is still there, so submit again: `sbatch 03_train.sbatch`.
- **Starting over with other settings.** Change `run_name` in `config.json`, or move `~/wildfire_runs_hpc/<run_name>` away.
- **A different image size or class count.** Run `02_prepare.sbatch` again first; it writes a separate data folder.
- **Partition not allowed for your account.** Edit the `#SBATCH --partition=` line, for example `courses` instead of `short` for the CPU jobs.
