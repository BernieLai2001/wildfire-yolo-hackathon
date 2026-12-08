"""INT8 export, NMS threshold and submission folder on the cluster (sections 6-8 of notebook 04), on CPU.

Candidates: by default the full-scale model (~/wildfire_runs_hpc/<run_name>/weights/best.pt) if it exists, otherwise the
finished tuning variants base, wide and img960. Others can be named on the command line as name=path@imgsz, e.g.
    python export.py base=~/wildfire_runs_hpc/tuning/base/weights/best.pt@640

Every candidate is exported to ONNX, its box decoding is cut off, its weights are quantized to INT8 (calibrated on
training images), and the submission's own predict.py scores it on the organizer validation images at their
original resolution with pycocotools, like the server. ONNX Runtime uses 2 threads, like the server, so ms/image is
a rough guide to the server's speed. Results: ~/wildfire_runs_hpc/export/. Run through export.sbatch."""
import json, os, random, shutil, subprocess, sys
import numpy as np   # used by the INT8 helpers (in the notebooks it comes from ext_lib.py)
from common import CFG, RAW, RUNS, SCRATCH, TUNE, TUNE_RUNS, HERE, SESSION_START, load_libs

load_libs(globals())
SIZE_LIMIT = 6_291_456                 # bytes, all submitted files together, strictly below (official rule)
CALIB_N, VAL_N, THREADS = 300, CFG["val_subset"], 2
IOU_LIST = [0.5, 0.6, 0.7, 0.8]
OUT, WORK = f"{RUNS}/export", f"{SCRATCH}/export"
KIT = f"{HERE}/starting_kit"
os.makedirs(OUT, exist_ok=True)
os.makedirs(WORK, exist_ok=True)

# ---- candidates
cands = {}
for arg in sys.argv[1:]:
    name, rest = arg.split("=", 1)
    path, size = rest.rsplit("@", 1)
    cands[name] = (os.path.expanduser(path), int(size))
if not cands:
    final = f"{RUNS}/{CFG['run_name']}/weights/best.pt"
    if os.path.exists(final):
        cands[CFG["run_name"]] = (final, CFG["imgsz"])
    else:
        for v in ("base", "wide", "img960"):
            w = f"{TUNE_RUNS}/{v}/weights/best.pt"
            if v in TUNE["variants"] and os.path.exists(w):
                cands[v] = (w, TUNE["variants"][v]["imgsz"])
assert cands, "No trained model found: train first, or name one as name=path@imgsz"
for n, (w, s) in cands.items():
    assert os.path.exists(w), f"{n}: {w} not found"
    print(f"candidate {n}: {w} at {s}")

# ---- validation images at original resolution (same fixed subset as prepare.py) and calibration images
val_dirs, train_dirs = find_split_dirs(RAW, "val"), find_split_dirs(RAW, "train")
assert val_dirs and train_dirs, f"No organizer data under {RAW}: run 01_download.sbatch first"
flat = f"{WORK}/valset"
if not os.path.exists(f"{flat}/val_coco.json"):
    shutil.rmtree(flat, ignore_errors=True)
    os.makedirs(f"{flat}/val/images")
    os.makedirs(f"{flat}/val/labels")
    for k, p in enumerate(sample_val(val_dirs, VAL_N, seed=0)):
        stem, ext = os.path.splitext(os.path.basename(p))
        lab = f"{os.path.dirname(os.path.dirname(p))}/labels/{stem}.txt"
        new = f"{k:05d}_{stem}"   # numbered: no clashes between the input folders
        os.symlink(p, f"{flat}/val/images/{new}{ext}")
        if os.path.exists(lab):
            os.symlink(lab, f"{flat}/val/labels/{new}.txt")
    coco_ground_truth(f"{flat}/data.yaml", f"{flat}/val_coco.json")
COCO_JSON, VAL_IMAGES = f"{flat}/val_coco.json", f"{flat}/val/images"
print(f"validation: {len(os.listdir(VAL_IMAGES)):,} images at original resolution")
train_imgs = [p for d in train_dirs for p in list_images(d)]
calib = random.Random(0).sample(train_imgs, min(CALIB_N, len(train_imgs)))

# ---- predict.py and its config (3 scored classes)
PREDICT_PY = f"{OUT}/predict.py"
shutil.copy(f"{HERE}/predict.py", PREDICT_PY)
names = ["Fire", "Smoke", "Ground vehicle"] + [None] * (CFG["n_classes"] - 3)
json.dump({"names": names}, open(f"{OUT}/predict_config.json", "w"))
CODE_BYTES = os.path.getsize(PREDICT_PY) + 300

# ---- 6. INT8 score and size of every candidate
res_path = f"{OUT}/int8_results.csv"
done = pd.read_csv(res_path, index_col=0) if os.path.exists(res_path) else pd.DataFrame()
for name, (w, sz) in cands.items():
    if name in done.index:
        print(f"{name}: already scored (delete its row in {res_path} to redo)")
        continue
    fp32 = cut_decode(export_onnx(name, w, sz, WORK), f"{OUT}/{name}_fp32.onnx")
    int8 = quantize_int8(fp32, f"{OUT}/{name}_int8.onnx", calib, PREDICT_PY)
    f = next(iter(score_like_server(fp32, PREDICT_PY, VAL_IMAGES, COCO_JSON, threads=THREADS).values()))
    q = next(iter(score_like_server(int8, PREDICT_PY, VAL_IMAGES, COCO_JSON, threads=THREADS).values()))
    size = os.path.getsize(int8)
    row = pd.DataFrame([{"weights": w, "imgsz": sz, "int8_file": int8, "bytes": size, "under_limit": size + CODE_BYTES < SIZE_LIMIT,
                         "FP32 mAP50-95": f["mAP50-95"], "INT8 mAP50-95": q["mAP50-95"],
                         "INT8 drop (points)": (f["mAP50-95"] - q["mAP50-95"]) * 100, "INT8 mAP50": q["mAP50"],
                         **{f"INT8 {k}": v for k, v in q.items() if k.startswith("AP50-95 ")},
                         "ms/image (2 threads)": q["ms/image"], **int8_report(int8, KIT)}], index=[name])
    done = pd.concat([done, row])
    done.to_csv(res_path)
print(done.drop(columns=["weights", "int8_file"]).to_string())
ok = done[done.under_limit.astype(bool)]
assert len(ok), f"No candidate under {SIZE_LIMIT:,} bytes"
FINAL = ok["INT8 mAP50-95"].idxmax()
print(f"\nBest INT8 candidate under the size limit: {FINAL}")

# ---- 7. NMS IoU threshold (the model runs once, only NMS is repeated)
iou = pd.DataFrame.from_dict(score_like_server(done.loc[FINAL, "int8_file"], PREDICT_PY, VAL_IMAGES, COCO_JSON,
                                               ious=IOU_LIST, threads=THREADS), orient="index")
iou.to_csv(f"{OUT}/nms_iou.csv")
print((iou.drop(columns=["ms/image"]) * 100).round(2).to_string())
BEST_IOU = float(iou["mAP50-95"].idxmax())
print(f"Best NMS IoU: {BEST_IOU}")

# ---- 8. Submission folder + zip, checked with the starting kit on 200 validation images
SUB = f"{OUT}/submission"
total = write_submission(SUB, done.loc[FINAL, "int8_file"], PREDICT_PY, {"names": names, "iou": BEST_IOU, "conf": 0.001})
print(f"{SUB}.zip: {total:,} bytes (limit: strictly below {SIZE_LIMIT:,}) -> {'OK' if total < SIZE_LIMIT else 'TOO LARGE'}")
chk = f"{WORK}/check"
shutil.rmtree(chk, ignore_errors=True)
os.makedirs(f"{chk}/images")
gt = json.load(open(COCO_JSON))
gt["images"] = gt["images"][:200]
ids = {im["id"] for im in gt["images"]}
gt["annotations"] = [a for a in gt["annotations"] if a["image_id"] in ids]
for im in gt["images"]:
    os.symlink(os.path.realpath(f"{VAL_IMAGES}/{im['file_name']}"), f"{chk}/images/{im['file_name']}")
json.dump(gt, open(f"{chk}/coco.json", "w"))
r = subprocess.run([sys.executable, f"{KIT}/check_submission.py", f"{SUB}.zip", "--images", f"{chk}/images",
                    "--coco", f"{chk}/coco.json"], capture_output=True, text=True)
print(r.stdout[-2500:], r.stderr[-1500:])

summary = dict(final_candidate=FINAL, weights=done.loc[FINAL, "weights"], imgsz=int(done.loc[FINAL, "imgsz"]),
               submission_zip=f"{SUB}.zip", submission_bytes=total, nms_iou=BEST_IOU, conf=0.001,
               int8_map50_95_server_metric=float(iou.loc[BEST_IOU, "mAP50-95"]),
               ms_per_image_2_threads=float(done.loc[FINAL, "ms/image (2 threads)"]), check_submission_exit_code=r.returncode)
json.dump(summary, open(f"{OUT}/summary.json", "w"), indent=2)
print(json.dumps(summary, indent=2))
print(f"\nDownload {SUB}.zip (OnDemand Files -> wildfire_runs_hpc/export) and upload it under My Submissions.")
