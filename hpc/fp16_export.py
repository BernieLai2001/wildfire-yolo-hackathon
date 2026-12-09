"""FP16 export and full local score (no INT8 loss; must still fit the size limit: about 5 MB for YOLO11n).
For each candidate: ONNX export, box decoding cut off, weights converted to float16 (inputs/outputs stay float32, so
predict.py is unchanged), then scored like the server on the same 3,000 validation images as export.py.
    python fp16_export.py name=path/to/best.pt [name2=...]
Results: ~/wildfire_runs_hpc/export_fp16/fp16_results.csv and <name>/submission.zip for each candidate."""
import os, sys
import numpy as np   # used by the shared helpers
import pandas as pd
from common import CFG, RUNS, SCRATCH, load_libs

load_libs(globals())
SIZE_LIMIT, THREADS = 6_291_456, 2
OUT, WORK = f"{RUNS}/export_fp16", f"{SCRATCH}/export_fp16"
os.makedirs(OUT, exist_ok=True)
os.makedirs(WORK, exist_ok=True)
V = f"{SCRATCH}/export/valset"                     # built by export.py (same fixed 3,000 images)
COCO_JSON, VAL_IMAGES = f"{V}/val_coco.json", f"{V}/val/images"
PREDICT_PY = f"{RUNS}/export/predict.py"
names = ["Fire", "Smoke", "Ground vehicle"] + [None] * (CFG["n_classes"] - 3)

import onnx
from onnxruntime.transformers.float16 import convert_float_to_float16

res_path = f"{OUT}/fp16_results.csv"
done = pd.read_csv(res_path, index_col=0) if os.path.exists(res_path) else pd.DataFrame()
for arg in sys.argv[1:]:
    name, w = arg.split("=", 1)
    w = os.path.expanduser(w)
    assert os.path.exists(w), f"{w} not found"
    fp32 = cut_decode(export_onnx(name, w, 640, WORK), f"{OUT}/{name}_fp32.onnx")
    fp16 = f"{OUT}/{name}_fp16.onnx"
    onnx.save(convert_float_to_float16(onnx.load(fp32), keep_io_types=True), fp16)
    sub = f"{OUT}/{name}/submission"
    total = write_submission(sub, fp16, PREDICT_PY, {"names": names, "iou": 0.7, "conf": 0.001})
    q = next(iter(score_like_server(fp16, PREDICT_PY, VAL_IMAGES, COCO_JSON, threads=THREADS).values()))
    row = pd.DataFrame([{"weights": w, "submission_zip": f"{sub}.zip", "bytes": total, "under_limit": total < SIZE_LIMIT,
                         "FP16 mAP50-95": q["mAP50-95"], "FP16 mAP50": q["mAP50"],
                         **{f"FP16 {k}": v for k, v in q.items() if k.startswith("AP50-95 ")},
                         "ms/image (2 threads)": q["ms/image"]}], index=[name])
    done = pd.concat([done[done.index != name], row])
    done.to_csv(res_path)
    print(row.drop(columns=["weights"]).T.to_string(), flush=True)
print(done.drop(columns=["weights", "submission_zip"]).to_string())
