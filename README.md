# Wildfire Detection Hackathon (Northeastern × Bayes Studio)

A YOLO11n detector for **fire, smoke and ground vehicles**, exported to ONNX with FP16 weights (earlier submissions: INT8).

| | |
|---|---|
| Final model | YOLO11n, 3 classes, 640 × 640 input, 2,597,537 parameters |
| ONNX file | 5,279,703 bytes, FP16 weights (whole submission 5,286,095 bytes; limit 6,291,456) |
| mAP50-95, 3,000 held-out validation images | **39.73 FP16** (FP32 39.72; INT8 would give 38.61) |
| Leaderboard (public test set) | **0.4357** (earlier: 0.3748, 0.3923, 0.4108 with INT8) |
| Speed | about 72 ms per image on 2 CPU threads (cluster CPU) |

The short report is [report/Wildfire_Report.pdf](report/Wildfire_Report.pdf). The dataset and the trained weights are not part of this repository.

## Repository layout

```
notebooks/            Colab / Kaggle notebooks (generated from notebooks/build/; edit the sources there)
  01_colab_organizer_to_kaggle   organizer zip -> 4 private Kaggle datasets
  02_colab_ab_class_ablation     3 vs 5 training classes, seed-noise check
  03_colab_external_data         D-Fire / FASDD: overlap check, drop vs pseudo-label variants
  04_colab_tuning                wide model, input size, augmentation, INT8 export (small scale)
  05_kaggle_full_training        stage 1 of the final model (20% of train, 12 epochs)
  06_kaggle_finetune             fine-tuning on unseen images on Kaggle
hpc/                  scripts for the Northeastern Explorer cluster (Slurm), see hpc/README.md
  finetune.py           stages 2-3 of the final model
  fresh_prepare.py      a subset of images that no earlier stage used, pre-resized, labels pre-scanned
  export.py             ONNX export, INT8 quantization, NMS threshold, submission.zip
  quant_eval.py, tta_eval.py, demo.py   calibration variants, flip test, demo images
submission/predict.py the inference script of the submission (box decoding, NMS)
scripts/              local data pipeline for the external datasets (see docs/data_pipeline.md)
report/               the report, the scripts that build it and the slides, results.json with every number
```

## How to reproduce the final model

The final model is trained in three stages. Each stage starts from the previous weights and uses training images
that the earlier stages did not use. Validation always uses the same 3,000 organizer validation images.

### 0. Data

1. Download the organizer data (`train_val.zip`, 595,905 train / 59,629 validation images, YOLO format).
2. Run `notebooks/01_colab_organizer_to_kaggle.ipynb` on a Colab CPU runtime. It converts the zip and uploads it as
   four **private** Kaggle datasets (`<name>-part1` … `-part4`). Keep the Kaggle API token in Colab Secrets.
3. Cluster setup, once (details in [hpc/README.md](hpc/README.md)): copy `hpc/` to `~/wildfire_hpc`, run
   `bash setup_env.sh` on a compute node, put `kaggle.json` in `~/.kaggle/`, set `kaggle_user` in `hpc/config.json`,
   then `sbatch 01_download.sbatch`.
4. Download the organizers' starting kit and put it in `hpc/starting_kit/` (used by `export.py` for the official checks).

### 1. Stage 1 on Kaggle: 20% of the training images, 12 epochs

`notebooks/05_kaggle_full_training.ipynb` with the four datasets as inputs and a T4 GPU, settings
`TRAIN_FRACTION = 0.2`, `EPOCHS = 12`, `N_CLASSES = 3`, `BATCH = 32`, `HYP = {"warmup_epochs": 1, "close_mosaic": 2}`
(the defaults). It pre-resizes a random 20% (seed 0) to 640 px and trains YOLO11n from COCO weights.
Download `best.pt` and upload it to the cluster as `~/wildfire_runs_hpc/kaggle/kaggle_best.pt`.

### 2. Stage 2 on the cluster: the 30k experiment subset, 15 epochs

```bash
cd ~/wildfire_hpc
sbatch tune_prepare.sbatch            # 5% experiment subset (seed 0) at 640 px -> /scratch/$USER/wildfire/tune_640_c3
sbatch finetune.sbatch 15 4 src=$HOME/wildfire_runs_hpc/kaggle/kaggle_best.pt \
    data=/scratch/$USER/wildfire/tune_640_c3/data.yaml name=kaggle_ft lr0=0.002
```

### 3. Stage 3 on the cluster: 200k unseen images, 5 epochs

```bash
srun -p short --cpus-per-task=1 --mem=8G python make_train_lists.py    # lists of all training images
sbatch --cpus-per-task=12 --mem=24G fresh_prepare.sbatch 40000          # then, in the same folder:
sbatch --cpus-per-task=12 --mem=24G fresh_prepare.sbatch 200000         # -> /scratch/$USER/wildfire/fresh_640_c3
sbatch finetune.sbatch 5 3.5 src=$HOME/wildfire_runs_hpc/kaggle_ft/weights/best.pt \
    data=/scratch/$USER/wildfire/fresh_640_c3/data.yaml name=kft_fresh lr0=0.002
```

`fresh_prepare.py` leaves out the images of stage 1 (the same seeded draw as notebook 05) and of the experiment
subset. It was run twice into the same folder (40,000, then 200,000 images; the second run keeps the files of the
first), which gave 201,008 images.

Fine-tuning settings (`finetune.py`): SGD, lr0 0.002 decaying to 0.0002, momentum 0.937, no warm-up, mosaic off in
the last epoch, batch 32, 640 px. Ultralytics keeps the epoch with the best validation mAP as `best.pt`.

### 4. Stage 4 on an H200: 142k more unseen images, 10 epochs (final model)

```bash
sbatch --cpus-per-task=12 --mem=24G fresh_prepare.sbatch ...   # fresh2_prepare.py (100k) and a third round
                                                               # (fresh3, stopped after 42k images) -> two folders
# merge both folders into one data.yaml (combo23.yaml), then:
sbatch -p gpu-short --gres=gpu:h200:1 --time=01:30:00 finetune.sbatch 10 1.0 \
    src=$HOME/wildfire_runs_hpc/kft_fresh/weights/best.pt data=/scratch/$USER/wildfire/combo23.yaml name=kfthA lr0=0.002
sbatch fp16_export.sbatch kfthA=$HOME/wildfire_runs_hpc/kfthA/weights/best.pt     # FP16 submission + full score
```

On an H200 an epoch took about 3 minutes (P100: about 25). Two short fine-tunes (2 epochs) before this had lowered
the score: with the linear schedule the learning rate never decays enough in 2 epochs. 10 epochs fixed it.
`fp16_export.py` (the same steps as `export.py`, but the weights are cast to float16 with float32 inputs/outputs)
writes `~/wildfire_runs_hpc/export_fp16/kfthA/submission.zip`.

### 5. INT8 export (earlier submissions)

```bash
sbatch export.sbatch kft_fresh=$HOME/wildfire_runs_hpc/kft_fresh/weights/best.pt@640
```

`export.py` exports ONNX (opset 17), cuts the constant box-decoding grid from the graph, quantizes the weights to INT8
(onnxruntime `quantize_static`, QDQ, per-channel, signed activations, 300 calibration images; the last layer of each
head branch keeps float activations with INT8 weights), scores the INT8 model with `submission/predict.py` and
pycocotools on the 3,000 validation images at original resolution (like the server), picks the NMS IoU threshold,
writes `~/wildfire_runs_hpc/export/submission.zip` and runs the starting kit's `check_submission.py`.

### Running the submission

```python
from predict import load_model, predict           # submission/predict.py, next to model.onnx
model = load_model("model.onnx")
detections = predict(model, image)                # image: H x W x 3 uint8 RGB
# [{"label": "Fire" | "Smoke" | "Ground vehicle", "box": [x_min, y_min, x_max, y_max], "score": 0.87}, ...]
```

Requirements: `onnxruntime`, `numpy`, `opencv-python`, `torch`, `torchvision` (for NMS).

## Rebuilding the report

```bash
cd report && python make_report.py                 # Wildfire_Report.pdf and figures/, from results.json
NODE_PATH=<folder with node_modules/pptxgenjs> APPLY_THEME=<path to apply_theme.js> node make_deck.js
```

The slides use four held-out validation images (`report/demo/`, made by `hpc/demo.py`); they are not included here
because they belong to the dataset.
