"""Build notebooks/05_kaggle_full_training.ipynb.
Usage: python build_05.py <exp_lib.py> <tune_lib.py> <kaggle_lib.py> <out.ipynb>"""
import sys
from nbtools import NB

exp_lib, tune_lib, kaggle_lib = (open(p).read() for p in sys.argv[1:4])
nb = NB()
nb.md("""
# Full-scale training on Kaggle (runs in the background, across several sessions)

Trains the final model on **all** organizer training images (595,905), using the private Kaggle datasets made by notebook 01. Unlike Colab, a Kaggle notebook started with **Save & Run All (Commit)** runs on Kaggle's servers: the browser can be closed and the computer turned off.

**Why it is faster than the Colab experiments:** training there was limited by the CPU (decoding 1280-pixel JPEGs and augmenting them), not the GPU. This notebook first rewrites every image at the training size (e.g. 640 on the long side) onto the session's local disk, so each training step decodes a quarter of the pixels, and it uses one data-loading process per CPU core.

**One Kaggle session lasts at most 12 hours**, and the full run needs more than that. So:
- Each session trains until shortly before its time limit, then stops cleanly after a finished epoch. Its output (`/kaggle/working`) keeps the run folder, including `resume.pt` (the checkpoint with the optimizer state).
- The next session takes that output as an input and continues from exactly that epoch. The learning-rate schedule and everything else continue as if there had been no break.
- Resizing is redone at the start of every session (local disk is not kept), which costs some minutes; the time is printed.

## How to run

**First session**
1. On Kaggle: **Create → New Notebook**, then **File → Import Notebook** and upload this `.ipynb`.
2. Right panel, **Session options**: Accelerator **GPU T4 x2** (one GPU is used; see the note below), **Internet on** (needed to install Ultralytics and download the starting weights). Persistence: none needed.
3. **Add Input** (right panel) → **Your Work → Datasets**: add all four `wildfire-organizer-small-part1` … `part4`.
4. Check the settings in section 0 (they should match the result of notebook 04).
5. Top right: **Save Version** → **Save & Run All (Commit)** → Save. You can close the browser now.

**Every following session** (after the previous one has finished, about 12 hours later)
1. Open the same notebook (Edit). **Add Input → Your Work → Notebooks**: add the **output of this notebook's latest version** (that is where `resume.pt` is). Remove an older output input if one is still attached.
2. Do not change section 0 (the settings are stored in the checkpoint; changes are ignored when resuming).
3. **Save Version → Save & Run All (Commit)** again.
4. Repeat until the log ends with `Training finished`. The final session also validates on all organizer validation images.

**Results** are in each version's **Output** tab: `runs/full/weights/best.pt` (the model to export to INT8 in notebook 04), `runs/full/results.csv`, and at the end `final_metrics.json`.

**Weekly GPU quota:** Kaggle gives about 30 GPU hours per week. Section 4 prints the measured time per epoch and how many sessions the run needs; if that is too many, start a new run with fewer `EPOCHS` (or a `TRAIN_FRACTION` below 1) before spending more sessions.

**Why only one GPU:** with two GPUs Ultralytics starts training in separate processes that would not get the "stop before the time limit" check, and training here is limited by the CPU anyway.
""")
nb.md("## 0. Configuration\n\nMatch these to the decisions of notebooks 02–04. They are fixed once the first session has started.")
nb.code("""
import time
SESSION_START = time.time()   # used to stop before Kaggle's 12-hour limit

# ======== Edit as needed (before the first session only) ========
RUN_NAME = "full"
N_CLASSES = 3            # 3 = fire, smoke, ground vehicle (option A); 5 = also aerial and sea vehicles (option B)
MODEL = "yolo11n.pt"     # starting weights; ignored when WIDE_WIDTH is set
WIDE_WIDTH = None        # e.g. 0.375 for the wider model of notebook 04 (section 2); None = use MODEL
WIDE_INIT = "yolo11s.pt" # the wider model starts from YOLO11s weights cut down to its width
IMGSZ = 640              # training input size; images are pre-resized to this long side
EPOCHS = 12
BATCH = 32               # Ultralytics scales the loss to a nominal batch of 64, so this mostly affects speed
HYP = {"warmup_epochs": 1, "close_mosaic": 2}  # augmentation and other settings from notebook 04, e.g. {"flipud": 0.5} or {"scale": 0.7}
TRAIN_FRACTION = 0.2     # share of the training images to use (1.0 = all)
TRAIN_ON_VAL = False     # True = also train on the organizer validation images (then validation scores are not independent)
VAL_SUBSET = 3000        # validation images checked after every epoch (all of them are used at the very end)
JPEG_QUALITY = 90
EXTRA_TRAIN_DIRS = []    # optional extra training data on Kaggle: folders that contain images/ and labels/ in our class ids

SESSION_LIMIT_H = 11.5   # Kaggle stops a session at 12 h; stop training before this, leaving time to save the output
FINAL_MARGIN_H = 0.3     # time kept for Ultralytics' final validation and for Kaggle to save the output
EXPECTED_PARTS = 4       # organizer datasets part1-part4
""")
nb.md("## 1. Setup")
nb.code("""
import os, subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics"], check=True)
print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True).stdout)
mem = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
print(f"CPU cores: {os.cpu_count()}, RAM: {mem:.0f} GB")
for d in ("/kaggle/working", "/kaggle/temp", "/kaggle/tmp", "/tmp"):
    if os.path.exists(d):
        print(f"free disk {d}: {os.statvfs(d).f_bavail * os.statvfs(d).f_frsize / 1e9:.0f} GB")
OUT = "/kaggle/working"
RUN_DIR = f"{OUT}/runs/{RUN_NAME}"
""")
nb.md("Helper functions (just run these cells):")
nb.code(exp_lib)
nb.code(tune_lib)
nb.code(kaggle_lib)
nb.md("""
## 2. Find the inputs

The organizer datasets (every `train` and `val` folder with `images/` and `labels/`) and, from the second session on, the previous session's output with `resume.pt`.
""")
nb.code("""
PREV_OUTPUT = "/runs/"   # folders of an earlier session's output are not training data
train_dirs = find_split_dirs(split="train", exclude=(PREV_OUTPUT,))
val_dirs = find_split_dirs(split="val", exclude=(PREV_OUTPUT,))
print("train folders:", *train_dirs, sep="\\n  ")
print("val folders:", *val_dirs, sep="\\n  ")
assert train_dirs and val_dirs, "No organizer data found: Add Input -> Your Work -> Datasets -> wildfire-organizer-small-part1..4"
if len(train_dirs) != EXPECTED_PARTS:
    print(f"[warning] found {len(train_dirs)} training folders, expected {EXPECTED_PARTS}: is every part added as an input?")
proc = glob.glob("/kaggle/input/**/processing.json", recursive=True)
target_names = {int(k): v for k, v in json.load(open(proc[0]))["target_names"].items()} if proc else \\
    {0: "fire", 1: "smoke", 2: "ground vehicle", 3: "aerial vehicle", 4: "sea vehicle"}
NAMES = {i: target_names[i] for i in range(N_CLASSES)}
KEEP = set(range(N_CLASSES))
print("classes:", NAMES)
for d in EXTRA_TRAIN_DIRS:
    assert os.path.isdir(f"{d}/images") and os.path.isdir(f"{d}/labels"), f"{d} needs images/ and labels/ folders"

resume_src, prev_epochs = find_resume(run_name=RUN_NAME)
finished_before = bool(glob.glob(f"/kaggle/input/**/{RUN_NAME}_finished.json", recursive=True))
if finished_before:
    print("The attached previous output says training is already finished; nothing to train.")
elif resume_src:
    print(f"Continuing from {resume_src} ({prev_epochs} of {EPOCHS} epochs done)")
else:
    print("No previous output attached: starting a new run")
""")
nb.md("""
## 3. Rewrite the images at the training size (local disk)

First a sample of 600 images measures size and speed, and the cell stops if the local disk is too small. Labels keep only the classes in `N_CLASSES` (images left without boxes stay as background examples, as in the experiments). Coordinates are relative, so resizing does not change them.
""")
nb.code("""
WORK = pick_work_dir()
DATA_DIR = f"{WORK}/train_{IMGSZ}"
print("scratch disk:", WORK, f"({free_gb(WORK):.0f} GB free)")
if not finished_before:
    t0 = time.time()
    src_train = train_dirs + (val_dirs if TRAIN_ON_VAL else [])
    n_train = sum(len(os.listdir(f"{d}/images")) for d in src_train)
    gb_per_img, ips = estimate_size(src_train, IMGSZ, JPEG_QUALITY, KEEP)
    need = gb_per_img * n_train * TRAIN_FRACTION
    print(f"{n_train:,} training images x {TRAIN_FRACTION} -> about {need:.0f} GB, about {n_train * TRAIN_FRACTION / ips / 60:.0f} minutes")
    assert need < free_gb(WORK) * 0.9, (f"Not enough local disk ({free_gb(WORK):.0f} GB free, about {need:.0f} GB needed): "
                                        "lower JPEG_QUALITY (e.g. 80) or TRAIN_FRACTION")
    tasks = plan_resize(src_train, DATA_DIR, "train", IMGSZ, JPEG_QUALITY, KEEP, fraction=TRAIN_FRACTION, seed=0)
    for k, d in enumerate(EXTRA_TRAIN_DIRS):   # extra data: same resizing, in its own folder
        tasks += plan_resize([d.rstrip("/")], f"{DATA_DIR}/extra{k}", "train", IMGSZ, JPEG_QUALITY, KEEP)
    run_resize(tasks, "Resizing training images")

    val_pick = set(sample_val(val_dirs, VAL_SUBSET, seed=0))
    run_resize(plan_resize(val_dirs, f"{WORK}/valsub_{IMGSZ}", "val", IMGSZ, JPEG_QUALITY, KEEP, pick=val_pick), "Resizing validation subset")
    TRAIN_ROOTS = [DATA_DIR] + [f"{DATA_DIR}/extra{k}" for k in range(len(EXTRA_TRAIN_DIRS))]
    DATA = write_data_yaml(f"{WORK}/data.yaml", TRAIN_ROOTS, f"{WORK}/valsub_{IMGSZ}", NAMES)
    print(f"Done in {(time.time() - t0) / 60:.0f} minutes; {free_gb(WORK):.0f} GB free; session time used {session_hours():.2f} h")
""")
nb.md("""
## 4. Train (or continue)

Stops by itself before the session limit (after a finished epoch) and keeps `resume.pt`. Per-epoch validation uses the `VAL_SUBSET` images.
""")
nb.code("""
if not finished_before:
    if resume_src:
        shutil.copytree(os.path.dirname(os.path.dirname(resume_src)), RUN_DIR, dirs_exist_ok=True)   # the whole run folder
        model = YOLO(f"{RUN_DIR}/weights/resume.pt")
        add_session_callbacks(model, RUN_DIR, SESSION_LIMIT_H, FINAL_MARGIN_H)
        model.train(resume=True, data=DATA, save_dir=RUN_DIR, workers=os.cpu_count(), device=0)
    else:
        if WIDE_WIDTH:
            cfg = wide_yaml(WIDE_WIDTH, f"{OUT}/wildfire-wide.yaml")
            start = sliced_init(cfg, WIDE_INIT, f"{OUT}/wide_init.pt") if WIDE_INIT else cfg
        else:
            start = MODEL
        model = YOLO(start)
        add_session_callbacks(model, RUN_DIR, SESSION_LIMIT_H, FINAL_MARGIN_H)
        model.train(data=DATA, epochs=EPOCHS, imgsz=IMGSZ, batch=BATCH, project=os.path.dirname(RUN_DIR), name=RUN_NAME,
                    exist_ok=True, plots=False, deterministic=False, seed=0, workers=os.cpu_count(), device=0, **HYP)
    done = epochs_done(RUN_DIR)
    res = pd.read_csv(f"{RUN_DIR}/results.csv")
    res.columns = [c.strip() for c in res.columns]
    print(f"\\nEpochs done: {done} of {EPOCHS}; session time used {session_hours():.2f} h")
    if "time" in res.columns and len(res) > 1:
        per_epoch = res["time"].diff().iloc[1:].median() / 3600
        left = EPOCHS - done
        per_session = max(1, int((SESSION_LIMIT_H - 1.0) / per_epoch))
        print(f"One epoch takes about {per_epoch:.2f} h -> {left} epochs left = about {left * per_epoch:.1f} GPU hours, "
              f"about {math.ceil(left / per_session)} more session(s) of up to {per_session} epochs")
""")
nb.md("""
## 5. When all epochs are done: validate on all organizer validation images

Runs only in the session that finishes training. Scores the three scored classes like notebooks 02–04 (Ultralytics' metric; the server's INT8 score is measured in notebook 04).
""")
nb.code("""
best = f"{RUN_DIR}/weights/best.pt"
left_h = SESSION_LIMIT_H + 0.4 - session_hours()
if not finished_before and epochs_done(RUN_DIR) >= EPOCHS and os.path.exists(best) and left_h < 1.6:
    # resizing all validation images takes about an hour with 4 CPU cores: skip it rather than hit the 12-hour limit
    print(f"Training finished, but only about {left_h:.1f} h of session time is left: the validation on all images is skipped "
          "(the export step scores the model anyway)")
    json.dump({"finished": time.strftime("%Y-%m-%d %H:%M")}, open(f"{RUN_DIR}/{RUN_NAME}_finished.json", "w"))
    shutil.copyfile(best, f"{OUT}/best.pt")
    print("Download best.pt from the Output tab.")
elif not finished_before and epochs_done(RUN_DIR) >= EPOCHS and os.path.exists(best):
    print(f"Training finished. Session time left: about {left_h:.1f} h")
    full_val = f"{WORK}/valfull_{IMGSZ}"
    run_resize(plan_resize(val_dirs, full_val, "val", IMGSZ, JPEG_QUALITY, KEEP), "Resizing all validation images")
    full_yaml = write_data_yaml(f"{WORK}/data_fullval.yaml", TRAIN_ROOTS, full_val, NAMES)
    row = evaluate(best, full_yaml, {i: n for i, n in enumerate(["fire", "smoke", "ground vehicles", "aerial vehicles", "sea vehicles"])},
                   IMGSZ, 32, device=0)
    json.dump({"weights": "runs/" + RUN_NAME + "/weights/best.pt", "imgsz": IMGSZ, "epochs": EPOCHS, "n_classes": N_CLASSES,
               "val_images": sum(len(os.listdir(f"{d}/images")) for d in val_dirs), **row},
              open(f"{OUT}/final_metrics.json", "w"), indent=2)
    show(pd.DataFrame([row]), ["AP50-95 (3 scored)", "AP50 (3 scored)", "AP50-95 fire", "AP50-95 smoke", "AP50-95 ground vehicles"])
    json.dump({"finished": time.strftime("%Y-%m-%d %H:%M")}, open(f"{RUN_DIR}/{RUN_NAME}_finished.json", "w"))
    shutil.copyfile(best, f"{OUT}/best.pt")
    print("Training finished. Download best.pt from the Output tab (or use it as an input of the INT8 step).")
elif not finished_before:
    print("Not finished yet: start the next session (see 'How to run' at the top).")
""")
nb.md("Scratch data on the local disk is not part of the output; only `/kaggle/working` is saved:")
nb.code("""
for root, dirs, files in os.walk(OUT):
    if "/." in root:
        continue
    for f in files:
        p = os.path.join(root, f)
        print(f"{os.path.getsize(p) / 1e6:8.1f} MB  {p}")
""")
nb.save(sys.argv[4])
