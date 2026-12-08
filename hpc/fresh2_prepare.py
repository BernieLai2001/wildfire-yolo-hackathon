"""Build a FRESH 640 training subset for fine-tuning: images that neither the Kaggle model (notebook 05: 20% of each
part, seed 0) nor the experiment subset (tune_640_c3) used. Labels are scanned here on CPU, so a GPU job can start
training at once. Second round: also leaves out the images of the first round (fresh_640_c3).
    python fresh2_prepare.py [n_images, default 100000]"""
import functools, json, os, random, sys, time
print = functools.partial(print, flush=True)
from collections import defaultdict
from common import TUNE, SCRATCH, CPUS, SESSION_START, load_libs, class_names, tune_data_root

load_libs(globals(), ("kaggle_lib.py",))
t0 = time.time()
N = int(sys.argv[1]) if len(sys.argv) > 1 else 100000
ROOT = f"{SCRATCH}/fresh2_640_c3"
VAL_ROOT = f"{tune_data_root(640)}/val"
LISTS = [f"{SCRATCH}/data_640_c5/train_60.txt", f"{SCRATCH}/data_640_c5/train_rest40.txt"]

# All training images, grouped by part folder (from the saved lists: no slow directory listing)
by_dir = defaultdict(list)
for lst in LISTS:
    for line in open(lst):
        p = line.strip()
        if p:
            by_dir[os.path.dirname(os.path.dirname(p))].append(p)
dirs = sorted(by_dir)
print("train folders:", *[f"{d} ({len(by_dir[d]):,})" for d in dirs], sep="\n  ")

# Images the Kaggle model saw: same draw as plan_resize(fraction=0.2, seed=0) in notebook 05
rng, kaggle_used = random.Random(0), set()
for d in dirs:
    imgs = sorted(by_dir[d])
    kaggle_used.update(os.path.basename(p) for p in rng.sample(imgs, int(len(imgs) * 0.2)))
tune_pick = json.load(open(f"{SCRATCH}/tune_pick_frac{TUNE['train_fraction']}_val{TUNE['val_n']}_seed{TUNE['seed']}.json"))
tune_used = {os.path.basename(p) for p in tune_pick["train"]}
used = kaggle_used | tune_used
rest = sorted(p for d in dirs for p in by_dir[d] if os.path.basename(p) not in used)
# first round: the same draws as fresh_prepare.py made (40000, then 200000 into the same folder)
first = set(random.Random(2).sample(rest, min(40000, len(rest)))) | set(random.Random(2).sample(rest, min(200000, len(rest))))
rest = [p for p in rest if p not in first]
pick = set(random.Random(3).sample(rest, min(N, len(rest))))
print(f"Kaggle model used {len(kaggle_used):,}, experiment subset {len(tune_used):,}, first fresh round {len(first):,}; "
      f"fresh pool {len(rest):,} -> picking {len(pick):,}")

keep, names = set(range(TUNE["n_classes"])), class_names(TUNE["n_classes"])
tasks = []   # built from the lists directly: listing the raw folders is very slow on /scratch
for k, d in enumerate(dirs):
    od = f"{ROOT}/train/in{k}/train"
    os.makedirs(f"{od}/images", exist_ok=True)
    os.makedirs(f"{od}/labels", exist_ok=True)
    for p in sorted(x for x in by_dir[d] if x in pick):
        stem = os.path.splitext(os.path.basename(p))[0]
        tasks.append((p, f"{d}/labels/{stem}.txt", f"{od}/images/{stem}.jpg", f"{od}/labels/{stem}.txt", 640, 90, keep))
data = write_data_yaml(f"{ROOT}/data.yaml", [f"{ROOT}/train"], VAL_ROOT, names)
print(f"{data} written (usable even if this job stops early). Resizing {len(tasks):,} images with {CPUS} workers")
run_resize(tasks, "fresh train @ 640", workers=CPUS)
print(f"Resized in {(time.time() - t0) / 60:.0f} minutes")

# Scan labels now (CPU) and save labels.cache, exactly as the training job will look for it
import yaml
from ultralytics.cfg import get_cfg
from ultralytics.data import build_yolo_dataset
cfg = yaml.safe_load(open(data))
build_yolo_dataset(get_cfg(overrides={"imgsz": 640, "workers": CPUS}), cfg["train"], 32, cfg, mode="train", stride=32)
build_yolo_dataset(get_cfg(overrides={"imgsz": 640, "workers": CPUS}), cfg["val"], 32, cfg, mode="val", stride=32)
print(f"Done in {(time.time() - t0) / 60:.0f} minutes. Next: sbatch finetune.sbatch ... data={data}")
