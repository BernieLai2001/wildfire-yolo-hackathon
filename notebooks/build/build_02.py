"""Build notebooks/02_colab_ab_class_ablation.ipynb.  Usage: python build_02.py <exp_lib.py> <out.ipynb>"""
import sys
from nbtools import NB, SETUP

lib = open(sys.argv[1]).read()
nb = NB()
nb.md("""
# Experiment 1: train on 3 classes or 5 classes? (+ seed repeat)

Only **fire, smoke and ground vehicles** are scored. The organizer labels also contain **aerial vehicles** and **sea vehicles**.

| Run | Training labels | Training seed | Role |
|---|---|---|---|
| **A** | 3 classes; aerial/sea vehicle boxes removed (those objects become background) | 0 | group 1 of the 2×3 design |
| **B** | all 5 classes (classes 3 and 4 are filtered out at inference) | 0 | group 4 of the 2×3 design |
| **A_s1** | same as A, same images | **1** | measures noise: how much the score moves when *only* the random seed changes |

All runs use the **same random subset** of the organizer data and identical settings. Only the per-class AP of fire, smoke and ground vehicles is compared (AP of classes 3/4 is ignored).

**Runtime:** Colab **GPU (T4)**. Each run takes roughly 2 hours; runs can be spread over several sessions.
Results and weights are written to Google Drive, so a disconnect loses at most the current epoch: re-run the cells and training resumes.

**Decision rule:** the measured seed noise sets the bar (see section 5). A difference larger than about twice the seed noise (and at least 1 point) is real; when A and B are within the noise, A is chosen because it is simpler.

This notebook also saves the subset and its settings to Drive (`base_config.json`, `organizer_sample_*.json`). Notebooks 03 and 04 reuse them, so every group of the experiment plan is trained and validated on exactly the same organizer images.
""")
nb.md("## 0. Configuration")
nb.code("""
# ======== Edit as needed ========
ZIP_PATH = "/content/drive/MyDrive/train_val.zip"   # organizer zip (shortcut path works)
RUNS = "/content/drive/MyDrive/wildfire_runs"        # all experiments save here (results, weights, experiment_log.csv)
DRIVE_OUT = f"{RUNS}/ab_classes"                     # this experiment's runs
WORK = "/content/ab"                                 # local working dir (wiped when the session ends)

# Settings shared by ALL small experiments (saved to base_config.json; notebooks 03 and 04 reuse them)
BASE = dict(
    train_frac=0.05,     # fraction of the organizer train split used for training (5% ~ 30k images)
    val_n=3000,          # number of images sampled from the organizer valid split
    data_seed=0,         # which images are sampled
    max_side=1280,       # larger images are downsized once during extraction (training is at imgsz)
    model="yolo11n.pt",  # COCO-pretrained YOLO11n; "yolo11n.yaml" trains from scratch
    epochs=20,
    imgsz=640,
    batch=32,
)

# Runs of this experiment: labels (3 or 5 classes) and training seed. Same images for all.
OPTIONS = {"A": dict(classes=3, seed=0), "B": dict(classes=5, seed=0), "A_s1": dict(classes=3, seed=1)}
RUN = ["A", "B", "A_s1"]   # which runs to train in this session, e.g. ["A_s1"] to add only the seed repeat
AUTO_DISCONNECT = True   # after the last cell finishes, release the GPU so no compute units are spent while idle
""")
nb.md("## 1. Setup")
nb.code(SETUP + """os.makedirs(DRIVE_OUT, exist_ok=True)
""")
nb.md("Shared helper functions (identical in notebooks 02, 03 and 04; just run this cell):")
nb.code(lib)
nb.md("""
## 2. Extract the subset

Reads the zip directly (no full extraction), writes the sampled images once to `WORK/images/`, then builds two label sets that share the image files (hard links, no extra disk space):
- `WORK/A/...` labels with classes 3 and 4 removed (also used by `A_s1`);
- `WORK/B/...` labels unchanged (5 classes).
""")
nb.code("""
save_base_config(RUNS, BASE)
name_set, cls_names, imgs = open_organizer(ZIP_PATH)
pick = sample_organizer(RUNS, imgs, BASE["train_frac"], BASE["val_n"], BASE["data_seed"])
org = prepare_organizer(ZIP_PATH, name_set, pick, WORK, BASE["max_side"], cache_dir=f"{RUNS}/cache")
data = {}
for n_cls, ds in ((3, "A"), (5, "B")):
    data[ds] = make_dataset(f"{WORK}/{ds}", organizer_items(org, n_cls), {i: cls_names[i] for i in range(n_cls)})
DATA_OF = {opt: data["A" if o["classes"] == 3 else "B"] for opt, o in OPTIONS.items()}
""")
nb.md("""
## 3. Train

Runs are saved to `DRIVE_OUT/<run>/`. A finished run is skipped; an interrupted one resumes from `last.pt` when this cell is run again.
""")
nb.code("""
for opt in RUN:
    train_run(f"{DRIVE_OUT}/{opt}", DATA_OF[opt], BASE["model"], BASE["epochs"], imgsz=BASE["imgsz"],
              batch=BASE["batch"], seed=OPTIONS[opt]["seed"])
""")
nb.md("""
## 4. Compare on the three scored classes

Validates each run's `best.pt` on the same validation images. Reported per scored class: AP50-95 (the competition metric), AP50, precision P and recall R, plus their means over the three scored classes. P and R are not used for the decision; they help explain it (low recall = missed objects, low precision = false alarms, AP50 much higher than AP50-95 = boxes found but not tight).
""")
nb.code("""
rows = {}
for opt in OPTIONS:
    best = f"{DRIVE_OUT}/{opt}/weights/best.pt"
    if os.path.exists(best):
        rows[opt] = evaluate(best, DATA_OF[opt], cls_names, BASE["imgsz"], BASE["batch"])
    else:
        print(f"{opt}: no best.pt yet")
res = pd.DataFrame.from_dict(rows, orient="index")
show(res)
""")
nb.md("""
## 5. Seed noise and verdict

`A` and `A_s1` differ only in the training seed, so their difference is pure chance. That measured noise sets the bar:
- difference > max(1 point, 2 × noise): **real**;
- difference < max(0.5 point, noise): **no real difference** (then take A, the simpler option);
- in between: unclear.

The noise is saved to `noise.json` on Drive and reused by notebooks 03 and 04. Results are appended to `experiment_log.csv`.
""")
nb.code("""
col = "AP50-95 (3 scored)"
if {"A", "A_s1"} <= set(res.index):
    noise = save_noise(RUNS, res.loc["A", col], res.loc["A_s1", col], "A", "A_s1")
    print(f"Seed noise: |A - A_s1| = {noise:.2f} points (saved to {RUNS}/noise.json)")
else:
    noise = load_noise(RUNS)
if {"A", "B"} <= set(res.index):
    d = (res.loc["B", col] - res.loc["A", col]) * 100
    print(f"B - A = {d:+.2f} points -> {judge(d, noise)}")
    pick_winner(res.loc[["A", "B"]], col, ["A", "B"], noise)
if len(res):
    append_log(RUNS, res, "exp1_classes", seed=[OPTIONS[o]["seed"] for o in res.index], **{k: v for k, v in BASE.items()})
""")
nb.md("## Release the GPU\n\nWith `AUTO_DISCONNECT = True` the runtime is released once everything above has finished (use **Runtime → Run all** before leaving). Results and weights are on Drive and the printed output stays on this page; nothing is lost.")
nb.code("""
if IN_COLAB and AUTO_DISCONNECT:
    from google.colab import runtime
    print("All done: releasing the runtime.")
    runtime.unassign()
""")
nb.save(sys.argv[2])
