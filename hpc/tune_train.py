"""Train one variant of tune_config.json: python tune_train.py <variant>. A finished variant is skipped; an
interrupted one continues from last.pt. Run through tune_array.sbatch (one GPU job per variant)."""
import os, sys
from common import TUNE, TUNE_RUNS, CPUS, SESSION_START, load_libs, tune_data_root

load_libs(globals())
name = sys.argv[1]
v = TUNE["variants"][name]
imgsz, epochs, batch = v["imgsz"], v.get("epochs", TUNE["epochs"]), v.get("batch", TUNE["batch"])
data = f"{tune_data_root(imgsz)}/data.yaml"
assert os.path.exists(data), f"{data} not found: run tune_prepare.sbatch first"
run_dir = f"{TUNE_RUNS}/{name}"
os.makedirs(TUNE_RUNS, exist_ok=True)
print(f"{name}: imgsz {imgsz}, {epochs} epochs, batch {batch}, extra settings {v.get('hyp', {})}; "
      f"GPU {torch.cuda.get_device_name(0)}, {CPUS} CPU workers -> {run_dir}")

done = epochs_done(run_dir)
last, best = f"{run_dir}/weights/last.pt", f"{run_dir}/weights/best.pt"
if done >= epochs and os.path.exists(best):
    print(f"{name}: already finished ({done} epochs)")
elif os.path.exists(last) and done > 0:
    print(f"{name}: continuing from {last} ({done} epochs done)")
    YOLO(last).train(resume=True, data=data, workers=CPUS, device=0)
else:
    if v.get("wide"):
        width, n, cfg = choose_width(TUNE["param_budget"], TUNE["n_classes"], f"{TUNE_RUNS}/_wide")
        model = sliced_init(cfg, TUNE["wide_init"], f"{TUNE_RUNS}/_wide/wide_init.pt") if TUNE["wide_init"] else cfg
    else:
        model = TUNE["model"]
    YOLO(model).train(data=data, epochs=epochs, imgsz=imgsz, batch=batch, project=TUNE_RUNS, name=name, exist_ok=True,
                      plots=False, deterministic=True, seed=0, workers=CPUS, device=0, **v.get("hyp", {}))
print(f"{name}: {epochs_done(run_dir)} of {epochs} epochs done")
