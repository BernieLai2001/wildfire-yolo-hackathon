"""Lists of all organizer training images, used by fresh_prepare.py and quant_eval.py (so that they never have to
list the raw folders, which is very slow on /scratch). Writes data_640_c5/train_60.txt and train_rest40.txt: a random
60/40 split (seed 0) of all training images. fresh_prepare.py reads both, so only their union matters there.
Run once, on a compute node:  srun -p short --cpus-per-task=1 --mem=8G python make_train_lists.py"""
import os, random
from common import RAW, SCRATCH, SESSION_START, load_libs

load_libs(globals(), ("kaggle_lib.py",))
imgs = [p for d in find_split_dirs(RAW, "train") for p in list_images(d)]
random.Random(0).shuffle(imgs)
k = int(len(imgs) * 0.6)
out = f"{SCRATCH}/data_640_c5"
os.makedirs(out, exist_ok=True)
for name, part in (("train_60.txt", imgs[:k]), ("train_rest40.txt", imgs[k:])):
    with open(f"{out}/{name}", "w") as f:
        f.write("\n".join(sorted(part)) + "\n")
    print(f"{out}/{name}: {len(part):,} images")
