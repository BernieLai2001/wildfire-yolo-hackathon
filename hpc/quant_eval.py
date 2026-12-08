"""Try other INT8 calibration settings for models that export.py already exported, to win back part of the INT8 drop.
Each variant is added to export/int8_results.csv as <name>_<variant>, so a later export.py or tta_eval.py run sees it
and keeps whichever scores best. Run through quant_eval.sbatch:
    python quant_eval.py [candidate names in int8_results.csv; default: the best one]
Variants: mm800 = MinMax on 800 calibration images (default is 300); pct = Percentile 99.999; pct99 = Percentile 99.99."""
import os, random, sys
import numpy as np
from common import RUNS, SCRATCH, HERE, SESSION_START, load_libs

load_libs(globals())
import onnxruntime.quantization as oq

OUT, WORK, KIT = f"{RUNS}/export", f"{SCRATCH}/export", f"{HERE}/starting_kit"
SIZE_LIMIT = 6_291_456
res_path = f"{OUT}/int8_results.csv"
done = pd.read_csv(res_path, index_col=0)
names = sys.argv[1:] or [done[done.under_limit.astype(bool)]["INT8 mAP50-95"].idxmax()]
COCO_JSON, VAL_IMAGES = f"{WORK}/valset/val_coco.json", f"{WORK}/valset/val/images"
PREDICT_PY = f"{OUT}/predict.py"          # copied there by export.py, with its predict_config.json
CODE_BYTES = os.path.getsize(PREDICT_PY) + 300

pool = []   # training images from the saved lists (no slow directory listing)
for lst in (f"{SCRATCH}/data_640_c5/train_60.txt", f"{SCRATCH}/data_640_c5/train_rest40.txt"):
    if os.path.exists(lst):
        pool += [l.strip() for l in open(lst) if l.strip()]
if not pool:
    pool = [p for d in find_split_dirs(f"{SCRATCH}/raw", "train") for p in list_images(d)]
pool.sort()

VARIANTS = {"mm800": (oq.CalibrationMethod.MinMax, {}, 800),
            "pct": (oq.CalibrationMethod.Percentile, {"CalibPercentile": 99.999}, 300),
            "pct99": (oq.CalibrationMethod.Percentile, {"CalibPercentile": 99.99}, 300)}
_orig = oq.quantize_static


def with_method(method, extra):
    def q(*a, **k):
        k["calibrate_method"] = method
        k["extra_options"] = {**k.get("extra_options", {}), **extra}
        return _orig(*a, **k)
    return q


for name in names:
    base = done.loc[name]
    fp32 = f"{OUT}/{name}_fp32.onnx"
    assert os.path.exists(fp32), f"{fp32} not found: run export.py with this candidate first"
    print(f"\n== {name}: INT8 now {base['INT8 mAP50-95'] * 100:.2f} (FP32 {base['FP32 mAP50-95'] * 100:.2f})")
    for v, (method, extra, n) in VARIANTS.items():
        key = f"{name}_{v}"
        if key in done.index:
            print(f"{key}: already scored")
            continue
        calib = random.Random(0).sample(pool, min(n, len(pool)))
        oq.quantize_static = with_method(method, extra)
        try:
            int8 = quantize_int8(fp32, f"{OUT}/{key}_int8.onnx", calib, PREDICT_PY)
        finally:
            oq.quantize_static = _orig
        q = next(iter(score_like_server(int8, PREDICT_PY, VAL_IMAGES, COCO_JSON, threads=2).values()))
        size = os.path.getsize(int8)
        row = pd.DataFrame([{**base.to_dict(), "int8_file": int8, "bytes": size, "under_limit": size + CODE_BYTES < SIZE_LIMIT,
                             "INT8 mAP50-95": q["mAP50-95"], "INT8 drop (points)": (base["FP32 mAP50-95"] - q["mAP50-95"]) * 100,
                             "INT8 mAP50": q["mAP50"], **{f"INT8 {k}": val for k, val in q.items() if k.startswith("AP50-95 ")},
                             "ms/image (2 threads)": q["ms/image"], **int8_report(int8, KIT)}], index=[key])
        done = pd.concat([done, row])
        done.to_csv(res_path)
        print(f"{key}: INT8 {q['mAP50-95'] * 100:.2f}  ({(q['mAP50-95'] - base['INT8 mAP50-95']) * 100:+.2f} vs now)")

cols = ["imgsz", "bytes", "FP32 mAP50-95", "INT8 mAP50-95", "INT8 drop (points)", "ms/image (2 threads)", "int8_check"]
print("\n" + done[[c for c in cols if c in done.columns]].to_string())
