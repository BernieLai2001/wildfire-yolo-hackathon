"""Resize the organizer images (downloaded by 01_download.sbatch) to the training size on /scratch and write the
data.yaml files. Safe to run again: finished images are skipped. Run through 02_prepare.sbatch."""
import os, time
from common import CFG, RAW, DATA_ROOT, CPUS, SESSION_START, load_libs, class_names

load_libs(globals(), ("kaggle_lib.py",))
t0 = time.time()
train_dirs = find_split_dirs(RAW, "train")
val_dirs = find_split_dirs(RAW, "val")
print("train folders:", *train_dirs, sep="\n  ")
print("val folders:", *val_dirs, sep="\n  ")
assert train_dirs and val_dirs, f"No organizer data under {RAW}: run 01_download.sbatch first"
if len(train_dirs) != len(CFG["kaggle_datasets"]):
    print(f"[warning] {len(train_dirs)} training folders for {len(CFG['kaggle_datasets'])} datasets")

side, q = CFG["imgsz"], CFG["jpeg_quality"]
keep = set(range(CFG["n_classes"]))
names = class_names(CFG["n_classes"])
os.makedirs(DATA_ROOT, exist_ok=True)
print(f"{CPUS} CPU cores; output {DATA_ROOT} ({free_gb(DATA_ROOT):.0f} GB free on the file system)")

src_train = train_dirs + (val_dirs if CFG["train_on_val"] else [])
gb, ips = estimate_size(src_train, side, q, keep, work=f"{DATA_ROOT}/_probe")
n = sum(len(os.listdir(f"{d}/images")) for d in src_train)
print(f"{n:,} training images -> about {gb * n * CFG['train_fraction']:.0f} GB")

tasks = plan_resize(src_train, f"{DATA_ROOT}/train", "train", side, q, keep, fraction=CFG["train_fraction"], seed=0)
for k, d in enumerate(CFG["extra_train_dirs"]):
    tasks += plan_resize([d.rstrip("/")], f"{DATA_ROOT}/train/extra{k}", "train", side, q, keep)
run_resize(tasks, "Resizing training images", workers=CPUS)

val_pick = set(sample_val(val_dirs, CFG["val_subset"], seed=0))
run_resize(plan_resize(val_dirs, f"{DATA_ROOT}/valsub", "val", side, q, keep, pick=val_pick), "Validation subset", workers=CPUS)
run_resize(plan_resize(val_dirs, f"{DATA_ROOT}/valfull", "val", side, q, keep), "All validation images", workers=CPUS)

roots = [f"{DATA_ROOT}/train"] + [f"{DATA_ROOT}/train/extra{k}" for k in range(len(CFG["extra_train_dirs"]))]
print(write_data_yaml(f"{DATA_ROOT}/data.yaml", roots, f"{DATA_ROOT}/valsub", names))
print(write_data_yaml(f"{DATA_ROOT}/data_fullval.yaml", roots, f"{DATA_ROOT}/valfull", names))
print(f"Done in {(time.time() - t0) / 60:.0f} minutes. Next: sbatch 03_train.sbatch")
