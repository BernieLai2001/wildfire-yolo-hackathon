"""Left-right flip test-time augmentation for an INT8 model that export.py already made. Scores the same model with and
without the flip (same validation images, same server-like metric, several NMS IoU thresholds) and writes a second
submission, ~/wildfire_runs_hpc/export/submission_tta.zip, with the flip switched on. Run through tta_eval.sbatch:
    python tta_eval.py [candidate name in int8_results.csv; default: the best one]"""
import json, os, shutil, subprocess, sys
import numpy as np
from common import RUNS, SCRATCH, HERE, SESSION_START, load_libs

load_libs(globals())
OUT, WORK, KIT = f"{RUNS}/export", f"{SCRATCH}/export", f"{HERE}/starting_kit"
IOU_LIST = [0.5, 0.6, 0.7, 0.8]
done = pd.read_csv(f"{OUT}/int8_results.csv", index_col=0)
ok = done[done.under_limit.astype(bool)]
NAME = sys.argv[1] if len(sys.argv) > 1 else ok["INT8 mAP50-95"].idxmax()
MODEL = done.loc[NAME, "int8_file"]
COCO_JSON, VAL_IMAGES = f"{WORK}/valset/val_coco.json", f"{WORK}/valset/val/images"
names = json.load(open(f"{OUT}/predict_config.json"))["names"]
print(f"candidate {NAME}: {MODEL}")

rows = {}
for tta in (False, True):
    d = f"{OUT}/tta_{'on' if tta else 'off'}"
    os.makedirs(d, exist_ok=True)
    shutil.copy(f"{HERE}/predict.py", f"{d}/predict.py")
    json.dump({"names": names, "flip_tta": tta}, open(f"{d}/predict_config.json", "w"))
    for iou, r in score_like_server(MODEL, f"{d}/predict.py", VAL_IMAGES, COCO_JSON, ious=IOU_LIST, threads=2).items():
        rows[(tta, iou)] = r
res = pd.DataFrame.from_dict(rows, orient="index")
res.index.names = ["flip_tta", "nms_iou"]
res.to_csv(f"{OUT}/tta_results.csv")
show = res.copy()
show[[c for c in show.columns if c != "ms/image"]] *= 100
print(show.round(2).to_string())

best_off = res.loc[False, "mAP50-95"].max()
best_iou = float(res.loc[True, "mAP50-95"].idxmax())
best_on = res.loc[(True, best_iou), "mAP50-95"]
print(f"\nwithout flip: {best_off * 100:.2f}   with flip (NMS IoU {best_iou}): {best_on * 100:.2f}   "
      f"gain {(best_on - best_off) * 100:+.2f} points (noise about 0.2; worth a submission above 1.0)")

SUB = f"{OUT}/submission_tta"
total = write_submission(SUB, MODEL, f"{OUT}/tta_on/predict.py", {"names": names, "iou": best_iou, "conf": 0.001, "flip_tta": True})
print(f"{SUB}.zip: {total:,} bytes")
chk = f"{WORK}/check"   # made by export.py: 200 validation images + coco.json
r = subprocess.run([sys.executable, f"{KIT}/check_submission.py", f"{SUB}.zip", "--images", f"{chk}/images",
                    "--coco", f"{chk}/coco.json"], capture_output=True, text=True)
print(r.stdout[-1500:], r.stderr[-1000:])
summary = dict(candidate=NAME, model=MODEL, map_without_flip=float(best_off), map_with_flip=float(best_on), nms_iou=best_iou,
               ms_without=float(res.loc[False, "ms/image"].iloc[0]), ms_with=float(res.loc[True, "ms/image"].iloc[0]),
               submission_zip=f"{SUB}.zip", submission_bytes=total, check_submission_exit_code=r.returncode)
json.dump(summary, open(f"{OUT}/tta_summary.json", "w"), indent=2)
print(json.dumps(summary, indent=2))
