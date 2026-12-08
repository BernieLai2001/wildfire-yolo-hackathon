"""Score every finished variant on the experiment's validation images and judge each against its reference with the
seed-noise rule of notebook 02. Also the quick input-size check (3a): the base model validated at several sizes.
Writes ~/wildfire_runs_hpc/tuning/results.csv and size_check.csv. Run through tune_compare.sbatch."""
import os
from common import TUNE, TUNE_RUNS, SESSION_START, load_libs, class_names, tune_data_root

load_libs(globals())
names, col, noise = class_names(5), "AP50-95 (3 scored)", TUNE["noise_points"]
real, same = thresholds(noise)
print(f"Seed noise {noise:.2f} points -> a difference is real above {real:.2f} points, no real difference below {same:.2f}")

rows = {}
for name, v in TUNE["variants"].items():
    best = f"{TUNE_RUNS}/{name}/weights/best.pt"
    if not os.path.exists(best):
        print(f"{name}: no best.pt yet")
        continue
    rows[name] = {"imgsz": v["imgsz"], "epochs": epochs_done(f"{TUNE_RUNS}/{name}"),
                  **evaluate(best, f"{tune_data_root(v['imgsz'])}/data.yaml", names, v["imgsz"], 16, device=0)}
res = pd.DataFrame.from_dict(rows, orient="index")
if len(res):
    res.to_csv(f"{TUNE_RUNS}/results.csv")
    metric_cols = [c for c in res.columns if c not in ("imgsz", "epochs")]
    print(res[["imgsz", "epochs"]].join((res[metric_cols] * 100).round(2))[
        ["imgsz", "epochs", col, "AP50 (3 scored)", "AP50-95 fire", "AP50-95 smoke", "AP50-95 ground vehicles"]].to_string())
    print()
    for v, ref in TUNE["compare"].items():
        if v in res.index and ref in res.index:
            d = (res.loc[v, col] - res.loc[ref, col]) * 100
            print(f"{v} vs {ref}: {d:+.2f} points -> {judge(d, noise)}")

base = f"{TUNE_RUNS}/base/weights/best.pt"
if os.path.exists(base):   # 3a: validation images at the largest size, so smaller sizes are plain downscaling
    big = tune_data_root(max(TUNE["imgsz_check"]))
    size = pd.DataFrame.from_dict({s: evaluate(base, f"{big}/data.yaml", names, s, 16, device=0) for s in TUNE["imgsz_check"]},
                                  orient="index")
    size.to_csv(f"{TUNE_RUNS}/size_check.csv")
    print("\nInput-size check (base model trained at 640, validated at each size):")
    print((size[[col, "AP50 (3 scored)", "R (3 scored)"]] * 100).round(2).to_string())
    s0 = TUNE["imgsz_check"][0]
    for s in TUNE["imgsz_check"][1:]:
        d = (size.loc[s, col] - size.loc[s0, col]) * 100
        print(f"{s} vs {s0}: {d:+.2f} points -> {judge(d, noise)}")
