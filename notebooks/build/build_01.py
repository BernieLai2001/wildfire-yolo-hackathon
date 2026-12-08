"""Assemble the cells into an .ipynb. Usage: python build.py <lib.py> <output.ipynb>"""
import json
import sys

lib = open(sys.argv[1]).read()
cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": s.strip("\n").splitlines(True)})


md("""
# Organizer data: Drive → health check → resize → private Kaggle dataset

Everything runs on a **Colab CPU runtime** (menu: Runtime → Change runtime type → CPU), so it uses no GPU quota, and the 100 GB of raw data never passes through your own computer.

| Step | What it does | Time (rough estimate) |
|---|---|---|
| 0 | Mount Drive, fill in the configuration | 1 minute |
| 1 | List the files in the zip, auto-detect the label format (YOLO / VOC / COCO) | A few seconds |
| 2 | Sampled health check: class names, resolution, sources, box sizes in pixels | A few minutes |
| 3 | Fill in the class mapping, trial-convert 200 images, estimate the total size after resizing | A few minutes |
| 4 | Split the data into parts (each fits on the local disk); convert part 1 and check it | 2–4 hours |
| 5 | Upload part 1, then convert + upload the other parts one by one (each a **private** Kaggle dataset); resumable per part | Several hours in total |

**Before you start:**
1. If the zip was shared with you, right-click it in Drive and choose **"Add shortcut to Drive"** (under "Organize" in newer versions). A shortcut does not use any of your storage. Do not choose "Make a copy": a free account has only 15 GB, which is not enough.
2. On Kaggle, go to Settings → API and create a token. Then, in Colab's left sidebar, open 🔑 **Secrets**, add two entries, `KAGGLE_USERNAME` and `KAGGLE_KEY`, and turn on "Notebook access". **Never put the token in the code.**
3. The organizer data includes images from private sources, so the Kaggle dataset must stay **Private**. Before uploading, confirm that the competition rules allow uploading the data to a third-party platform.

**Output format (per part):** `{train,val,test or all}/images/*.jpg` plus `labels/*.txt` (YOLO format), along with `manifest.csv` (source, original size, new size and perceptual hash of every image) and `processing.json` (the parameters used for this run, for reproducibility).
""")

md("## 0. Configuration")
code("""
# ======== Edit as needed ========
ZIP_PATH = "/content/drive/MyDrive/train_val.zip"   # path of the zip in Drive (a shortcut's path also works)
OUT_DIR = "/content/organizer_small"                    # output directory for the resized data (Colab local disk)

DEFAULT_MAX_SIDE = 1280   # by default, resize the long side down to this (small images are not upscaled)
HIGH_MAX_SIDE = 2048      # images with small targets (e.g. aerial) are kept up to this size
SMALL_BOX_PX = 12         # if, after resizing to the default size, the smallest box's short side is < this, use HIGH_MAX_SIDE instead
JPEG_QUALITY = 90
HEALTH_SAMPLE = 20000     # number of images sampled for the health check; None means all images

# Class name in the labels -> class id in the converted data. Set a class to None to drop its boxes.
# The organizer data.yaml has 5 classes; the competition scores only the first 3. Classes 3 and 4 are kept
# here so that dropping or using them can be decided later without reprocessing (scripts/00_link_organizer.py
# drops them by default when the data is linked for training).
CLASS_MAP = {"fire": 0, "smoke": 1, "ground vehicles": 2, "aerial vehicles": 3, "sea vehicles": 4}
TARGET_NAMES = {0: "fire", 1: "smoke", 2: "ground vehicle", 3: "aerial vehicle", 4: "sea vehicle"}

# manifest.csv (with a perceptual hash of every image, used later to check overlap with external datasets)
# is also copied here, so a Colab notebook can use it without downloading the data from Kaggle. About 100 MB.
MANIFEST_COPY = "/content/drive/MyDrive/wildfire_runs/organizer_manifest.csv"

KAGGLE_DATASET = "your-kaggle-username/wildfire-organizer-small"   # lowercase letters, digits and hyphens only
KAGGLE_TITLE = "Wildfire organizer data (resized)"
""")

code("""
import os, shutil, sys
try:
    import imagehash
except ImportError:
    os.system("pip install -q imagehash")
IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")
assert os.path.exists(ZIP_PATH), f"File not found: {ZIP_PATH}. Check the path, or first use \\"Add shortcut to Drive\\" in Drive"
print(f"Zip size: {os.path.getsize(ZIP_PATH) / 1e9:.1f} GB")
free = shutil.disk_usage(os.path.dirname(OUT_DIR) or "/").free / 1e9
print(f"Free local disk: {free:.0f} GB; CPU cores: {os.cpu_count()}")
# Reading from Google Drive is partly waiting on the network, so use more worker processes than CPU cores;
# convert_all lowers this further if free memory is short (Colab CPU runtimes have about 12 GB)
IO_WORKERS = max(4, 3 * (os.cpu_count() or 2))
""")

md("Helper functions (just run this cell, no changes needed):")
code(lib)

md("## 1. List the files in the zip\n\nNothing is extracted; only the zip's directory is read. Check the directory tree, the label format, and whether the data is split into folders by source or scene.")
code("""
zf = zipfile.ZipFile(ZIP_PATH)
ms = list_zip(zf)
ZINFO = {m.filename: m for m in ms}
FMT = detect_format(ms)
print(f"\\nDetected label format: {FMT}")
""")

md("""
## 2. Sampled health check

Focus on three things:
- **Class names**: you need them to fill in `CLASS_MAP` in the next step.
- **Sources**: do the directory names separate wildfires, urban fires, street scenes and aerial images? This will be needed later to split the validation set by source.
- **Share of small boxes**: after resizing to 640, 960 and 1280, what fraction of boxes have a short side under 8 or 16 pixels? This decides the training input size, and whether to train on tiles.
""")
code("""
recs_sample = build_records(zf, ms, FMT, sample=HEALTH_SAMPLE)
img_df, box_df = health_report(recs_sample)
""")

md("""
## 3. Fill in the class mapping, trial-convert and estimate

`CLASS_MAP` in step 0 is pre-filled for the organizer `data.yaml` (fire, smoke, ground vehicles, aerial vehicles, sea vehicles). Check that it covers every class name printed by the health check; the cell below stops if one is missing.
""")
code("""
assert CLASS_MAP is not None, "Please fill in CLASS_MAP first"
seen = set(box_df.cls) if len(box_df) else set()
missing = seen - set(CLASS_MAP)
assert not missing, f"These class names are not mapped yet (set unwanted ones to None): {missing}"
print("Class mapping:", {k: (TARGET_NAMES.get(v) if v is not None else "ignored") for k, v in CLASS_MAP.items()})

# Trial-convert 200 images to estimate the total size after resizing
import random
trial_dir = "/content/_trial"
shutil.rmtree(trial_dir, ignore_errors=True)
trial = random.Random(0).sample(recs_sample, min(200, len(recs_sample)))
man = convert_all(ZIP_PATH, trial, trial_dir, CLASS_MAP, DEFAULT_MAX_SIDE, HIGH_MAX_SIDE, SMALL_BOX_PX, JPEG_QUALITY, IO_WORKERS, zinfo=ZINFO)
n_img_total = sum(1 for m in ms if ext(m.filename) in IMG_EXTS)
est = dir_size_gb(trial_dir) / len(trial) * n_img_total
high = sum(choose_max_side(r, DEFAULT_MAX_SIDE, HIGH_MAX_SIDE, SMALL_BOX_PX) > DEFAULT_MAX_SIDE for r in recs_sample) / len(recs_sample)
print(f"Estimated size after resizing: about {est:.1f} GB ({n_img_total:,} images); images kept at high resolution (> {DEFAULT_MAX_SIDE}): about {high:.1%}")
print(f"Free local disk: {shutil.disk_usage('/content' if IN_COLAB else '.').free / 1e9:.0f} GB")
""")

md("""
## 4. Split into parts, convert part 1 and check it

The converted data (about 60 GB) does not fit on Colab's local disk (about 45 GB), and uploading needs about the same space again for a temporary zip. So the data is processed in `N_PARTS` parts of roughly equal size: convert a part, upload it as its own private Kaggle dataset, delete it locally, continue with the next.

- Images are read in the order they are stored in the zip, which is much faster over Google Drive than jumping around.
- This step converts **part 1 only**, so you can check the result (counts, size, speed, sample images with boxes) before anything is uploaded.
- Every image's perceptual hash (pHash) goes into the `phash` column of each part's `manifest.csv`; later deduplication against external datasets reuses these hashes.
- Images are rotated upright according to their EXIF orientation before saving (Ultralytics does the same when loading images); label coordinates are left unchanged.
""")
code("""
N_PARTS = 4                                                   # ~15 GB per part
PARTS_STATE = f"{os.path.dirname(MANIFEST_COPY)}/organizer_parts"   # progress and per-part manifests, on Drive
os.makedirs(PARTS_STATE, exist_ok=True)
import time

if "recs_all" not in globals():
    recs_all = build_records(zf, ms, FMT, read_size=False)   # sizes are read by the parallel workers instead
info = ZINFO
recs_all.sort(key=lambda r: info[r["member"]].header_offset)  # zip storage order: sequential reads
total_bytes = sum(info[r["member"]].compress_size for r in recs_all)
PARTS, acc = [[] for _ in range(N_PARTS)], 0
for r in recs_all:  # contiguous blocks of about equal size in bytes
    PARTS[min(N_PARTS - 1, int(acc * N_PARTS / total_bytes))].append(r)
    acc += info[r["member"]].compress_size
for k, p in enumerate(PARTS, 1):
    print(f"part {k}: {len(p):,} images, {sum(info[r['member']].compress_size for r in p) / 1e9:.1f} GB in the zip")


def part_dir(k):
    return f"{OUT_DIR}/part{k}"


def part_done(k):
    return os.path.exists(f"{PARTS_STATE}/part{k}.done")


def convert_part(k):
    \"\"\"Convert part k to OUT_DIR/part{k} (resumes if files already exist); writes processing.json and saves the manifest to Drive.\"\"\"
    d = part_dir(k)
    free = shutil.disk_usage(os.path.dirname(OUT_DIR) or "/").free / 1e9
    print(f"\\n=== Part {k}/{N_PARTS}: {len(PARTS[k - 1]):,} images; free local disk {free:.0f} GB ===")
    t0 = time.time()
    man = convert_all(ZIP_PATH, PARTS[k - 1], d, CLASS_MAP, DEFAULT_MAX_SIDE, HIGH_MAX_SIDE, SMALL_BOX_PX, JPEG_QUALITY, IO_WORKERS, chunksize=32, zinfo=ZINFO)
    sec = time.time() - t0
    json.dump(dict(zip_path=os.path.basename(ZIP_PATH), zip_bytes=os.path.getsize(ZIP_PATH), format=FMT, part=k, n_parts=N_PARTS,
                   default_max_side=DEFAULT_MAX_SIDE, high_max_side=HIGH_MAX_SIDE, small_box_px=SMALL_BOX_PX,
                   jpeg_quality=JPEG_QUALITY, class_map=CLASS_MAP, target_names=TARGET_NAMES,
                   n_images=len(man), seconds=round(sec)),
              open(f"{d}/processing.json", "w"), ensure_ascii=False, indent=2)
    shutil.copyfile(f"{d}/manifest.csv", f"{PARTS_STATE}/manifest_part{k}.csv")
    print(f"Part {k}: {dir_size_gb(d):.1f} GB, {sec / 60:.0f} minutes ({len(man) / max(sec, 1):.1f} images/s)")
    return man


def merge_manifests():
    \"\"\"organizer_manifest.csv on Drive = all finished parts (used by notebook 03 for the overlap check).\"\"\"
    fs = [f"{PARTS_STATE}/manifest_part{k}.csv" for k in range(1, N_PARTS + 1) if os.path.exists(f"{PARTS_STATE}/manifest_part{k}.csv")]
    if fs:
        m = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
        m.to_csv(MANIFEST_COPY, index=False)
        print(f"{MANIFEST_COPY}: {len(m):,} of {len(recs_all):,} images ({len(fs)} of {N_PARTS} parts)")


if part_done(1):
    print("Part 1 is already uploaded; go on with step 5.")
else:
    manifest = convert_part(1)
    merge_manifests()
""")

md("### Check part 1\n\nCounts per split, then boxes drawn on a few sample images to confirm that classes and positions are correct. The speed printed above (images/s) tells how long the other parts will take.")
code("""
if not part_done(1):
    print(manifest.groupby("split").agg(images=("out", "size"), boxes=("n_box", "sum")).to_string())
    split0 = manifest.split.value_counts().index[0]
    sheet = preview(part_dir(1), split0, TARGET_NAMES)
    display(sheet) if IN_COLAB else sheet.save("/tmp/preview.jpg")
    left = sum(len(p) for p in PARTS[1:]) / max(1, len(manifest) / max(1, json.load(open(f"{part_dir(1)}/processing.json"))["seconds"]))
    print(f"Remaining parts at the same speed: about {left / 3600:.1f} hours of conversion (plus upload time)")
""")

md("""
## 5. Upload all parts to private Kaggle datasets

For each part that is not finished yet: convert it (part 1 is already converted), upload it as the private dataset `<KAGGLE_DATASET>-part<k>`, mark it done on Drive, then delete it from the local disk.

- **If Colab disconnects**, run all cells again (steps 0–3, then this one; the trial in step 3 is quick). Finished parts are skipped; an interrupted part starts over.
- The upload uses `--dir-mode zip`: each directory is zipped (on the local disk, which is why the parts are small) and uploaded as one file, which is much faster than hundreds of thousands of small files. Kaggle extracts them on arrival.
- `kaggle datasets create` creates **private** datasets. Afterwards, **check on the Kaggle website that each part shows as Private**.
- Keep the tab open: free Colab may disconnect an idle session. Each part takes roughly a few hours.
""")
code("""
if IN_COLAB:
    from google.colab import userdata
    os.environ["KAGGLE_USERNAME"] = userdata.get("KAGGLE_USERNAME")
    os.environ["KAGGLE_KEY"] = userdata.get("KAGGLE_KEY")
assert "your-kaggle-username" not in KAGGLE_DATASET, "Set KAGGLE_DATASET in step 0 to <your Kaggle username>/<dataset name>"


def upload_part(k):
    d = part_dir(k)
    slug = f"{KAGGLE_DATASET}-part{k}"
    json.dump({"title": f"{KAGGLE_TITLE} part {k} of {N_PARTS}", "id": slug, "licenses": [{"name": "other"}]},
              open(f"{d}/dataset-metadata.json", "w"))
    for cmd in (["kaggle", "datasets", "create", "-p", d, "--dir-mode", "zip"],
                ["kaggle", "datasets", "version", "-p", d, "--dir-mode", "zip", "-m", "reupload"]):
        r = subprocess.run(cmd, capture_output=True, text=True)
        out = (r.stdout + r.stderr).strip()
        print(" ".join(cmd[:3]), "->", out[-600:])
        if r.returncode == 0 and "error" not in out.lower():
            return slug
        if "already" not in out.lower():   # only fall back to "version" if the dataset already exists
            break
    raise RuntimeError(f"Upload of part {k} failed (see above). The converted part stays in {d}; fix the problem and re-run this cell.")


import subprocess
for k in range(1, N_PARTS + 1):
    if part_done(k):
        print(f"part {k}: already uploaded")
        continue
    if not (os.path.exists(f"{part_dir(k)}/processing.json") and os.path.exists(f"{PARTS_STATE}/manifest_part{k}.csv")):
        convert_part(k)
        merge_manifests()
    slug = upload_part(k)
    open(f"{PARTS_STATE}/part{k}.done", "w").write(slug)
    shutil.rmtree(part_dir(k))
    print(f"part {k}: uploaded to https://www.kaggle.com/datasets/{slug} and deleted locally")
merge_manifests()
print("Done." if all(part_done(k) for k in range(1, N_PARTS + 1)) else "Not all parts are done yet: re-run this cell.")
""")

md("""
## Next steps

- In a Kaggle notebook, add **all parts** via **Add Input** in the right sidebar; they will be at `/kaggle/input/<dataset-name>-part1/` ... `-part4/`. `scripts/00_link_organizer.py --src <part1> <part2> <part3> <part4>` merges them into one dataset.
- If the original data has no train/val/test split, all images are in `all/`. When splitting, **group by source** (see the `source` column of `manifest.csv`); do not split purely at random.
- The original zip stays on Drive; this notebook together with `processing.json` is the reproducible record of how the data was processed.
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "name": "python3"},
                                   "language_info": {"name": "python"}, "colab": {"provenance": []}},
      "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open(sys.argv[2], "w"), ensure_ascii=False, indent=1)
print("ok", len(cells), "cells")
