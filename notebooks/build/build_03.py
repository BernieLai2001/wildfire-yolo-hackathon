"""Build notebooks/03_colab_external_data.ipynb.  Usage: python build_03.py <lib01.py> <exp_lib.py> <ext_lib.py> <out.ipynb>"""
import sys
from nbtools import NB, SETUP

lib01, exp_lib, ext_lib = (open(p).read() for p in sys.argv[1:4])
nb = NB()
nb.md("""
# Experiment 2: add external datasets? (groups 2, 3, 5, 6 of the 2×3 design)

The external datasets (D-Fire, FASDD_CV) have fire and smoke boxes but **no vehicle boxes**: their vehicles would teach the model "vehicles are background". Three ways to handle that, each with 3-class (A) and 5-class (B) labels:

| | no external data | external, drop images with vehicles | external + pseudo-labelled vehicles |
|---|---|---|---|
| **A** (3 classes) | group 1 (notebook 02, run `A`) | group 2 `A_drop` | group 3 `A_pseudo` |
| **B** (5 classes) | group 4 (notebook 02, run `B`) | group 5 `B_drop` | group 6 `B_pseudo` |

- **drop**: a large COCO-pretrained detector (YOLO11x) looks for vehicles in every external image; images where it finds one (of a class this option trains on) are removed. For A that is ground vehicles only (boats and planes are background in A anyway); for B also airplanes and boats.
- **pseudo**: confident detections (≥ 0.5) are added as boxes; images with an uncertain detection (0.25–0.5) are removed.

**Part 1 (CPU runtime is enough): overlap check.** The organizer data comes from many public sources, so the external datasets may already be inside it. Part 1 measures that. If most external images are already there, adding them brings little new: skip Part 2.

**Part 2 (GPU runtime): train groups 2, 3, 5, 6** with exactly the settings and organizer images of notebook 02, then rank all six groups using the seed noise measured there.

Before you start:
1. Run notebook 02 first (at least its sections 1–2), so `base_config.json` and the organizer subset exist on Drive.
2. For Kaggle downloads: Colab **Secrets** (key icon) `KAGGLE_USERNAME` and `KAGGLE_KEY`, with notebook access on (the same ones as notebook 01).
3. Best: notebook 01 has finished, so `organizer_manifest.csv` with image hashes is on Drive. Otherwise Part 1 hashes all organizer images from the zip itself (1–3 hours; done once and cached).
""")
nb.md("## 0. Configuration")
nb.code("""
# ======== Edit as needed ========
ZIP_PATH = "/content/drive/MyDrive/train_val.zip"
RUNS = "/content/drive/MyDrive/wildfire_runs"
DRIVE_OUT = f"{RUNS}/external"
WORK = "/content/ext_exp"
MANIFEST = f"{RUNS}/organizer_manifest.csv"        # written by notebook 01 (has a phash column)

# External datasets. source: "kaggle:<owner>/<dataset>", an http(s) link to a zip, or a zip path (e.g. on Drive).
# Empty source = skip. class_map: label name -> "fire" / "smoke" / None; None = map automatically by name.
EXTERNAL = {
    "dfire": dict(source="kaggle:sayedgamal99/smoke-fire-detection-yolo", class_map=None),
    # FASDD_CV: download FASDD_CV.zip from Science Data Bank (https://doi.org/10.57760/sciencedb.j00104.00103),
    # put it on Drive, and keep this path (or change it to where you put the zip).
    # FASDD: the download cell below fills in where each zip is (Drive if you put it there, else local disk).
    # A part whose zip is missing is skipped, so download only the parts you want to test.
    "fasdd_cv": dict(source="", class_map=None),    # ground cameras
    "fasdd_uav": dict(source="", class_map=None),   # drones
    "fasdd_rs": dict(source="", class_map=None),    # satellites
}
DUP_THRESHOLD = 4          # Hamming distance <= this counts as the same image

# Direct download links for the FASDD zips (Science Data Bank: https://doi.org/10.57760/sciencedb.j00104.00103).
# Click a file's download arrow there, copy the link from the browser's download list, cancel, paste it here.
# Empty = do not download (a zip already on Drive is used as is).
FASDD_LINKS = {
    "FASDD_CV.zip": "",    # 11.48 GB
    "FASDD_UAV.zip": "",   # 13.87 GB
    "FASDD_RS.zip": "",    # 4.38 GB
}

# Pseudo-labels
PSEUDO_MODEL = "yolo11x.pt"
PSEUDO_IMGSZ = 1280
CONF, LOW = 0.5, 0.25

RUN = ["A_drop", "A_pseudo", "B_drop", "B_pseudo"]   # groups to train in this session
AUTO_DISCONNECT = True   # after the last cell finishes, release the GPU so no compute units are spent while idle

# Defaults, only used if notebook 02 has not saved base_config.json yet (keep them equal to notebook 02)
BASE_DEFAULT = dict(train_frac=0.05, val_n=3000, data_seed=0, max_side=1280, model="yolo11n.pt", epochs=20, imgsz=640, batch=32)
""")
nb.md("## 1. Setup")
nb.code(SETUP + """os.makedirs(DRIVE_OUT, exist_ok=True)
if IN_COLAB:
    from google.colab import userdata
    for k in ("KAGGLE_USERNAME", "KAGGLE_KEY"):
        try:
            os.environ[k] = userdata.get(k)
        except Exception:
            print(f"Secret {k} not set (only needed for kaggle: sources)")
""")
nb.md("Helper functions (just run these three cells): zip reading from notebook 01, shared experiment helpers, external-data helpers.")
nb.code(lib01)
nb.code(exp_lib)
nb.code(ext_lib)
nb.md("""
## Download the FASDD zips

Each zip in `FASDD_LINKS` is downloaded to the **local disk** of this runtime (`/content/external_zips`, about 30 GB for all three; Drive is usually too small). A zip you put yourself in `RUNS/external_zips/` on Drive is used instead and not downloaded. Local files are lost when the runtime is deleted: Part 2 in a new session simply downloads them again (keep the links filled in). Resumes if interrupted; a complete zip is skipped.
""")
nb.code("""
import shutil, zipfile
drive_zips, local_zips = f"{RUNS}/external_zips", "/content/external_zips"
os.makedirs(local_zips, exist_ok=True)
print(f"Free local disk: {shutil.disk_usage(local_zips).free / 1e9:.0f} GB")
for fname, url in FASDD_LINKS.items():
    key = "fasdd_" + fname[len("FASDD_"):-len(".zip")].lower()      # FASDD_CV.zip -> fasdd_cv
    on_drive, local = f"{drive_zips}/{fname}", f"{local_zips}/{fname}"
    if os.path.exists(on_drive) and zipfile.is_zipfile(on_drive):
        EXTERNAL[key]["source"] = on_drive
        print(f"{fname}: using the copy on Drive")
        continue
    if not (os.path.exists(local) and zipfile.is_zipfile(local)):
        if not url:
            print(f"{fname}: no link set, skipped")
            continue
        print(f"Downloading {fname} ...")
        get_ipython().system(f'wget -c -q --show-progress --progress=bar:force:noscroll -O "{local}" "{url}"')
    if zipfile.is_zipfile(local):
        EXTERNAL[key]["source"] = local
        print(f"{fname}: OK, {os.path.getsize(local) / 1e9:.2f} GB")
    else:
        size = os.path.getsize(local) if os.path.exists(local) else 0
        print(f"{fname}: NOT a valid zip ({size:,} bytes). If the progress bar stopped early, run this cell again to resume. "
              f"If the file is tiny, the link needs a login or has expired: copy a fresh link, delete {local}, run again.")
""")
nb.md("""
## Part 1. Overlap with the organizer data

Downloads each external dataset, converts it (same resizing as the organizer data), checks that fire and smoke are not swapped (fire boxes must be warmer in colour), hashes every image and compares it with **all** organizer images (train and valid). Saves the result to `RUNS/external/pool.csv`.

How to read the report: `share` = fraction of that dataset already in the organizer data. Only `new_images` can add anything.
- share high (say > 70%) for every dataset: little to gain, skip Part 2 (and say so in the experiment log);
- otherwise: run Part 2. Duplicates are excluded from training anyway (they bring nothing new, and their labels would conflict with the organizer labels, e.g. missing vehicle boxes).
""")
nb.code("""
BASE = load_base_config(RUNS, BASE_DEFAULT)
name_set, cls_names, imgs = open_organizer(ZIP_PATH)
# Datasets already in RUNS/external/pool.csv are reused; only newly added ones are downloaded and hashed.
org_hash = organizer_hashes(MANIFEST, f"{RUNS}/organizer_phash.csv", ZIP_PATH, imgs)
pool = build_pool(RUNS, WORK, EXTERNAL, org_hash, BASE["max_side"], DUP_THRESHOLD)
""")
nb.md("""
## Part 2. Train groups 2, 3, 5, 6 (GPU)

1. The same organizer subset as notebook 02 is extracted, plus the same fraction (`train_frac`) of the new external images, so the external share matches what full-scale training would use.
2. YOLO11x runs once over the sampled external images; detections are cached on Drive (`detections.json`).
3. Four training sets are built and trained with the settings of notebook 02. Validation is always the same organizer images.
""")
nb.code("""
BASE = load_base_config(RUNS, BASE_DEFAULT)
pick = sample_organizer(RUNS, imgs, BASE["train_frac"], BASE["val_n"], BASE["data_seed"])
org = prepare_organizer(ZIP_PATH, name_set, pick, WORK, BASE["max_side"], cache_dir=f"{RUNS}/cache")
ext_pick = sample_external(RUNS, pool, BASE["train_frac"], BASE["data_seed"], DUP_THRESHOLD)
ext_rows = external_rows(RUNS, WORK, EXTERNAL, ext_pick, BASE["max_side"])
dets = pseudo_detect([p for p, _ in ext_rows], f"{DRIVE_OUT}/detections.json", PSEUDO_MODEL, PSEUDO_IMGSZ, LOW)

names = {n: {i: cls_names[i] for i in range(n)} for n in (3, 5)}
data = {"A": make_dataset(f"{WORK}/A", organizer_items(org, 3), names[3]),
        "B": make_dataset(f"{WORK}/B", organizer_items(org, 5), names[5])}
stats = {}
for g, (n_cls, variant) in GROUPS.items():
    rows, stats[g] = group_external(ext_rows, dets, n_cls, variant, CONF, LOW)
    items = organizer_items(org, n_cls)
    items["train"] = items["train"] + rows
    data[g] = make_dataset(f"{WORK}/{g}", items, names[n_cls])
print(pd.DataFrame(stats).fillna(0).astype(int).to_string())
""")
nb.code("""
for g in RUN:
    train_run(f"{DRIVE_OUT}/{g}", data[g], BASE["model"], BASE["epochs"], imgsz=BASE["imgsz"], batch=BASE["batch"], seed=0)
""")
nb.md("""
## Compare all six groups

Groups 1 and 4 are notebook 02's `A` and `B` (and `A_s1` is shown for reference). All are validated here on the same organizer images and scored on the three scored classes.

Recommendation rule: highest AP50-95 wins, unless a **simpler** group is within the noise of it. Simplicity order: no external data < drop < pseudo-labels, and 3 classes < 5 classes. The recommended group is the starting point of notebook 04 (`BASE_GROUP`).
""")
nb.code("""
RUN_DIRS = {"A": f"{RUNS}/ab_classes/A", "B": f"{RUNS}/ab_classes/B", "A_s1": f"{RUNS}/ab_classes/A_s1",
            **{g: f"{DRIVE_OUT}/{g}" for g in GROUPS}}
DATA_OF = {"A_s1": data["A"], **data}
rows = {}
for g, d in RUN_DIRS.items():
    best = f"{d}/weights/best.pt"
    if os.path.exists(best):
        rows[g] = evaluate(best, DATA_OF[g], cls_names, BASE["imgsz"], BASE["batch"])
    else:
        print(f"{g}: no best.pt yet")
res = pd.DataFrame.from_dict(rows, orient="index")
col = "AP50-95 (3 scored)"
show(res.sort_values(col, ascending=False))
noise = load_noise(RUNS)
six = res.drop(index=["A_s1"], errors="ignore")
SIMPLICITY = ["A", "B", "A_drop", "B_drop", "A_pseudo", "B_pseudo"]
if len(six) > 1:
    choice = pick_winner(six, col, SIMPLICITY, noise)
    for g in six.index:
        if g != choice:
            d = (six.loc[choice, col] - six.loc[g, col]) * 100
            print(f"  {choice} vs {g}: {d:+.2f} points -> {judge(d, noise)}")
    json.dump({"recommended": choice, "noise_points": noise}, open(f"{RUNS}/exp2_recommendation.json", "w"))
new = res.loc[[g for g in res.index if g in GROUPS]]
if len(new):
    append_log(RUNS, new, "exp2_external", external_sources=json.dumps({k: v["source"] for k, v in EXTERNAL.items()}),
               pseudo_model=PSEUDO_MODEL, conf=CONF, low=LOW, **BASE)
""")
nb.md("## Release the GPU\n\nWith `AUTO_DISCONNECT = True` the runtime is released once everything above has finished (use **Runtime → Run all** before leaving). Results and weights are on Drive and the printed output stays on this page; nothing is lost.")
nb.code("""
if IN_COLAB and AUTO_DISCONNECT:
    from google.colab import runtime
    print("All done: releasing the runtime.")
    runtime.unassign()
""")
nb.save(sys.argv[4])
