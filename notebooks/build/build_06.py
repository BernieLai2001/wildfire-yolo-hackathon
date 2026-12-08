"""Build notebooks/06_kaggle_finetune.ipynb.  Usage: python build_06.py <exp_lib.py> <tune_lib.py> <kaggle_lib.py> <out.ipynb>"""
import sys
from nbtools import NB

exp_lib, tune_lib, kaggle_lib = (open(p).read() for p in sys.argv[1:4])
nb = NB()
nb.md("""
# Fine-tuning the Kaggle model (after notebook 05)

Takes `best.pt` from a finished run of notebook 05 and trains it for a few more epochs on training images that run did **not** use, with a small learning rate and no warm-up. The trained weights are refined, not disturbed. The original `best.pt` stays as it is; the export step scores both and keeps the better one.

## How to run

1. On Kaggle: **Create → New Notebook**, then **File → Import Notebook** and upload this `.ipynb`.
2. **Session options**: Accelerator **GPU T4 x2**, **Internet on**.
3. **Add Input**:
   - **Your Work → Datasets**: all four `wildfire-organizer-small-part1` … `part4`;
   - **Your Work → Notebooks**: the **output of notebook 05** (its finished version, which has `runs/full/weights/best.pt`).
4. Keep section 0 as it is: `PREV_FRACTION` and `PREV_SEED` must match notebook 05, so that the images that run used are left out.
5. **Save Version → Save & Run All (Commit) → Save**. The browser can be closed.

**Result:** the version's **Output** tab, `runs/full_ft/weights/best.pt` (also copied to `best_ft.pt`).
""")
nb.md("## 0. Configuration")
nb.code("""
import time
SESSION_START = time.time()

# ======== Edit as needed ========
N_CLASSES = 3            # must match notebook 05
IMGSZ = 640              # must match notebook 05
PREV_FRACTION = 0.2      # TRAIN_FRACTION of notebook 05: its images are left out here
PREV_SEED = 0            # seed notebook 05 used to pick them
FT_FRACTION = 0.2        # share of all training images to fine-tune on (taken from the images notebook 05 did not use)
FT_EPOCHS = 3
FT_LR0 = 0.002           # notebook 05 used Ultralytics' automatic optimizer (lr 0.01); a fifth of that refines the weights
BATCH = 32
VAL_SUBSET = 3000        # same fixed validation subset as notebook 05
JPEG_QUALITY = 90
SESSION_LIMIT_H = 11.5
FINAL_MARGIN_H = 0.3
RUN_NAME = "full_ft"
""")
nb.md("## 1. Setup")
nb.code("""
import os, subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics"], check=True)
print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True).stdout)
print(f"CPU cores: {os.cpu_count()}")
OUT = "/kaggle/working"
RUN_DIR = f"{OUT}/runs/{RUN_NAME}"
""")
nb.md("Helper functions (just run these cells):")
nb.code(exp_lib)
nb.code(tune_lib)
nb.code(kaggle_lib)
nb.md("## 2. Find the inputs: organizer data and the model of notebook 05")
nb.code("""
PREV_OUTPUT = "/runs/"
train_dirs = find_split_dirs(split="train", exclude=(PREV_OUTPUT,))
val_dirs = find_split_dirs(split="val", exclude=(PREV_OUTPUT,))
print("train folders:", *train_dirs, sep="\\n  ")
print("val folders:", *val_dirs, sep="\\n  ")
assert train_dirs and val_dirs, "No organizer data found: Add Input -> Your Work -> Datasets -> wildfire-organizer-small-part1..4"
cands = sorted(glob.glob("/kaggle/input/**/runs/full/weights/best.pt", recursive=True))
assert cands, "No best.pt of notebook 05 found: Add Input -> Your Work -> Notebooks -> the output of notebook 05"
SRC = cands[0]
print("model to fine-tune:", SRC)
proc = glob.glob("/kaggle/input/**/processing.json", recursive=True)
target_names = {int(k): v for k, v in json.load(open(proc[0]))["target_names"].items()} if proc else \\
    {0: "fire", 1: "smoke", 2: "ground vehicle", 3: "aerial vehicle", 4: "sea vehicle"}
NAMES = {i: target_names[i] for i in range(N_CLASSES)}
KEEP = set(range(N_CLASSES))
""")
nb.md("## 3. Images notebook 05 did not use, resized to the training size")
nb.code("""
WORK = pick_work_dir()
t0 = time.time()
used = {t[0] for t in plan_resize(train_dirs, f"{WORK}/_plan", "train", IMGSZ, JPEG_QUALITY, KEEP, fraction=PREV_FRACTION, seed=PREV_SEED)}
shutil.rmtree(f"{WORK}/_plan", ignore_errors=True)
rest = sorted(p for d in train_dirs for p in list_images(d) if p not in used)
n_all = len(rest) + len(used)
pick = set(random.Random(1).sample(rest, min(len(rest), int(n_all * FT_FRACTION))))
print(f"{n_all:,} training images: {len(used):,} used by notebook 05, {len(rest):,} not used -> {len(pick):,} for fine-tuning")
DATA_DIR = f"{WORK}/ft_{IMGSZ}"
run_resize(plan_resize(train_dirs, DATA_DIR, "train", IMGSZ, JPEG_QUALITY, KEEP, pick=pick), "Resizing fine-tuning images")
val_pick = set(sample_val(val_dirs, VAL_SUBSET, seed=0))
run_resize(plan_resize(val_dirs, f"{WORK}/valsub_{IMGSZ}", "val", IMGSZ, JPEG_QUALITY, KEEP, pick=val_pick), "Resizing validation subset")
DATA = write_data_yaml(f"{WORK}/data_ft.yaml", [DATA_DIR], f"{WORK}/valsub_{IMGSZ}", NAMES)
print(f"Done in {(time.time() - t0) / 60:.0f} minutes; session time used {session_hours():.2f} h")
""")
nb.md("## 4. Fine-tune\n\nSGD with a small learning rate and no warm-up (bias learning rate included); the last epoch without mosaic, like the end of notebook 05. Stops by itself before the session limit.")
nb.code("""
model = YOLO(SRC)
add_session_callbacks(model, RUN_DIR, SESSION_LIMIT_H, FINAL_MARGIN_H)
model.train(data=DATA, epochs=FT_EPOCHS, imgsz=IMGSZ, batch=BATCH, project=os.path.dirname(RUN_DIR), name=RUN_NAME, exist_ok=True,
            optimizer="SGD", lr0=FT_LR0, lrf=0.1, momentum=0.937, warmup_epochs=0, warmup_bias_lr=0.0, close_mosaic=1,
            plots=False, deterministic=False, seed=0, workers=os.cpu_count(), device=0)
print(f"Epochs done: {epochs_done(RUN_DIR)} of {FT_EPOCHS}; session time used {session_hours():.2f} h")
""")
nb.md("## 5. Compare with the model of notebook 05 (same validation subset, Ultralytics' metric)")
nb.code("""
names5 = {i: n for i, n in enumerate(["fire", "smoke", "ground vehicles", "aerial vehicles", "sea vehicles"])}
best = f"{RUN_DIR}/weights/best.pt"
res = pd.DataFrame.from_dict({"notebook 05": evaluate(SRC, DATA, names5, IMGSZ, 32, device=0),
                              "fine-tuned": evaluate(best, DATA, names5, IMGSZ, 32, device=0)}, orient="index")
show(res, ["AP50-95 (3 scored)", "AP50 (3 scored)", "AP50-95 fire", "AP50-95 smoke", "AP50-95 ground vehicles"])
shutil.copyfile(best, f"{OUT}/best_ft.pt")
res.to_csv(f"{OUT}/finetune_compare.csv")
print("Download best_ft.pt from the Output tab.")
""")
nb.save(sys.argv[4])
