"""Shared setup for prepare.py and train.py on the Explorer cluster.
The helper code is the same as in the notebooks (lib/ holds copies of notebooks/build/*_lib.py)."""
import json, os, time

HERE = os.path.dirname(os.path.abspath(__file__))
CFG = json.load(open(os.path.join(HERE, "config.json")))
USER = os.environ.get("USER", "me")
SCRATCH = os.environ.get("WILDFIRE_SCRATCH", f"/scratch/{USER}/wildfire")
RAW = f"{SCRATCH}/raw"
DATA_ROOT = f"{SCRATCH}/data_{CFG['imgsz']}_c{CFG['n_classes']}"
RUNS = os.path.join(os.environ.get("HOME", HERE), "wildfire_runs_hpc")   # results in home (scratch may be purged)
CPUS = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 2))
SESSION_START = time.time()


def load_libs(namespace, names=("exp_lib.py", "tune_lib.py", "kaggle_lib.py")):
    """Run the helper files in one namespace, exactly as the notebook cells do."""
    for n in names:
        exec(compile(open(os.path.join(HERE, "lib", n)).read(), n, "exec"), namespace)


def class_names(n_classes):
    names = {0: "fire", 1: "smoke", 2: "ground vehicles", 3: "aerial vehicles", 4: "sea vehicles"}
    return {i: names[i] for i in range(n_classes)}


TUNE = json.load(open(os.path.join(HERE, "tune_config.json")))
TUNE_RUNS = f"{RUNS}/tuning"


def tune_data_root(imgsz):
    return f"{SCRATCH}/tune_{imgsz}_c{TUNE['n_classes']}"
