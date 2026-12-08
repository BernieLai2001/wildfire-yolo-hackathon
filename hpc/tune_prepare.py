"""Build the experiment subset (same images for every variant) at every image size the variants use, from the
organizer data downloaded by 01_download.sbatch. Run through tune_prepare.sbatch."""
import json, os, random, time
from common import TUNE, RAW, SCRATCH, CPUS, SESSION_START, load_libs, class_names, tune_data_root

load_libs(globals(), ("kaggle_lib.py",))
t0 = time.time()
train_dirs, val_dirs = find_split_dirs(RAW, "train"), find_split_dirs(RAW, "val")
assert train_dirs and val_dirs, f"No organizer data under {RAW}: run 01_download.sbatch first"

pick_path = f"{SCRATCH}/tune_pick_frac{TUNE['train_fraction']}_val{TUNE['val_n']}_seed{TUNE['seed']}.json"
if os.path.exists(pick_path):
    pick = json.load(open(pick_path))
else:   # a fixed random subset, saved so that every size and every later run uses the very same images
    rng = random.Random(TUNE["seed"])
    tr = [p for d in train_dirs for p in list_images(d)]
    va = [p for d in val_dirs for p in list_images(d)]
    pick = {"train": sorted(rng.sample(tr, int(len(tr) * TUNE["train_fraction"]))),
            "val": sorted(rng.sample(va, min(TUNE["val_n"], len(va))))}
    json.dump(pick, open(pick_path, "w"))
print(f"subset: {len(pick['train']):,} training and {len(pick['val']):,} validation images -> {pick_path}")

keep, names = set(range(TUNE["n_classes"])), class_names(TUNE["n_classes"])
sizes = sorted({v["imgsz"] for v in TUNE["variants"].values()} | {max(TUNE["imgsz_check"])})
for s in sizes:
    root = tune_data_root(s)
    run_resize(plan_resize(train_dirs, f"{root}/train", "train", s, 90, keep, pick=set(pick["train"])), f"train @ {s}", workers=CPUS)
    run_resize(plan_resize(val_dirs, f"{root}/val", "val", s, 90, keep, pick=set(pick["val"])), f"val @ {s}", workers=CPUS)
    print(write_data_yaml(f"{root}/data.yaml", [f"{root}/train"], f"{root}/val", names))
print(f"Done in {(time.time() - t0) / 60:.0f} minutes. Next: sbatch tune_array.sbatch")
