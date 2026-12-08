"""Build notebooks/04_colab_tuning.ipynb.  Usage: python build_04.py <lib01.py> <exp_lib.py> <ext_lib.py> <tune_lib.py> <submission/predict.py> <out.ipynb>"""
import sys
from nbtools import NB, SETUP

lib01, exp_lib, ext_lib, tune_lib, predict_src = (open(p).read() for p in sys.argv[1:6])
nb = NB()
nb.md("""
# Experiment 3: model size, input size, INT8, thresholds, augmentation

Starts from the best data setup found in experiments 1–2 (`BASE_GROUP`, e.g. `A` or `A_pseudo`) and tests the remaining choices, most important first:

| # | Question | How | Training? |
|---|---|---|---|
| 3a | Does a larger **input size** help? (many tiny boxes) | validate the existing model at 640 / 800 / 960 | no (minutes) |
| 2 | Does a **wider model** that still fits in 6 MB beat YOLO11n? | train `wide` (width chosen to fit the parameter budget) | yes (~3.5 h) |
| 3b | Train at 960 if 3a showed a gain | train `img960` | optional (~4.5 h) |
| 5 | **Augmentation**: vertical flip (aerial images), stronger scale jitter (small objects) | `aug_base` vs `aug_flipud` / `aug_scale`, 40 epochs each | optional (~4.5 h each) |
| 1 | How much does **INT8** cost, and does the submission fit in 6 MB? | export every candidate to ONNX INT8, score it with the submission's own `predict.py` and the server's metric | no |
| 4 | Best **NMS IoU threshold** | sweep on the final INT8 candidate | no (minutes) |
| | **Submission folder** | `predict.py` + `predict_config.json` + `model.onnx`, checked with the starting kit | no |

Why some choices are *not* tested: weight decay (L2) and the learning rate stay at Ultralytics defaults, which are well tuned for large datasets; early stopping is only a safety net for the final run (`patience`), not a setting to tune.

Augmentation runs use 40 epochs and their own 40-epoch baseline (`aug_base`): stronger augmentation needs longer training to pay off, so comparing it with a 20-epoch run would be unfair.

**Runtime:** Colab **GPU (T4)**. All runs are saved to Drive and resume after a disconnect.
""")
nb.md("## 0. Configuration")
nb.code("""
# ======== Edit as needed ========
ZIP_PATH = "/content/drive/MyDrive/train_val.zip"
RUNS = "/content/drive/MyDrive/wildfire_runs"
DRIVE_OUT = f"{RUNS}/tuning"
WORK = "/content/tune"

BASE_GROUP = "A"   # winner of experiments 1-2 (see RUNS/exp2_recommendation.json): A, B, A_drop, A_pseudo, B_drop or B_pseudo

# Only needed if BASE_GROUP uses external data (must be the same as in notebook 03)
EXTERNAL = {
    "dfire": dict(source="kaggle:sayedgamal99/smoke-fire-detection-yolo", class_map=None),
    "fasdd_cv": dict(source="", class_map=None),
}
CONF, LOW, DUP_THRESHOLD = 0.5, 0.25, 4

# 2. Wider model
PARAM_BUDGET = 5.5e6       # parameters; width 0.375 = 5.46 M parameters -> about 5.98 MB as ONNX INT8 (limit 6,291,456 bytes)
WIDE_INIT = "yolo11s.pt"   # start from YOLO11s weights cut down to the narrower layers; None = random init

# 3. Input size
IMGSZ_CHECK = [640, 800, 960]
BIG_IMGSZ, BIG_BATCH = 960, 16

# 5. Augmentation (Ultralytics defaults: flipud=0.0, scale=0.5; hsv_h stays small so fire keeps its colour)
AUG_EPOCHS = 40
AUG_VARIANTS = {"aug_base": {}, "aug_flipud": {"flipud": 0.5}, "aug_scale": {"scale": 0.7}}

# Which runs to train in this session ("wide", "img960", and the names in AUG_VARIANTS)
RUN = ["wide"]
AUTO_DISCONNECT = True   # after the last cell finishes, release the GPU so no compute units are spent while idle

# 1. INT8 export: ONNX with INT8 weights (QDQ), the format the scoring server runs (onnxruntime on CPU)
SIZE_LIMIT = 6_291_456     # bytes, all submitted files together, strictly below (official rule)
CALIB_N = 300              # calibration images, taken from the training subset (never the validation images)
STARTING_KIT = f"{RUNS}/starting_kit"   # upload the organizers' starting kit folder here (for the official checks)
SERVER_LIBS = ["onnx==1.23.2", "onnxruntime==1.29.0", "pycocotools"]   # versions in the scoring Docker image

# 4. Thresholds
IOU_LIST = [0.5, 0.6, 0.7, 0.8]

BASE_DEFAULT = dict(train_frac=0.05, val_n=3000, data_seed=0, max_side=1280, model="yolo11n.pt", epochs=20, imgsz=640, batch=32)
""")
nb.md("## 1. Setup")
nb.code(SETUP + """os.makedirs(DRIVE_OUT, exist_ok=True)
if IN_COLAB:
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", *SERVER_LIBS])
    if r.returncode:  # e.g. no wheel of that exact version for this Python
        print("[warning] could not install the scoring server's exact versions; using the latest instead")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "onnx", "onnxruntime", "pycocotools"], check=True)
    from google.colab import userdata
    for k in ("KAGGLE_USERNAME", "KAGGLE_KEY"):
        try:
            os.environ[k] = userdata.get(k)
        except Exception:
            pass
""")
nb.md("Helper functions (just run these cells):")
nb.code(lib01)
nb.code(exp_lib)
nb.code(ext_lib)
nb.code(tune_lib)
nb.md("The submission's inference script (`submission/predict.py` in the project). Running this cell only stores its text; section 6 writes it to Drive and uses it for every INT8 score, so what is measured here is exactly what the server runs:")
nb.code("PREDICT_SRC = " + repr(predict_src))
nb.md("## 2. Rebuild the training set of `BASE_GROUP`\n\nSame organizer images as notebooks 02/03; for an external-data group also the same external images and the cached pseudo-labels from notebook 03.")
nb.code("""
BASE = load_base_config(RUNS, BASE_DEFAULT)
name_set, cls_names, imgs = open_organizer(ZIP_PATH)
pick = sample_organizer(RUNS, imgs, BASE["train_frac"], BASE["val_n"], BASE["data_seed"])
org = prepare_organizer(ZIP_PATH, name_set, pick, WORK, BASE["max_side"], cache_dir=f"{RUNS}/cache")
N_CLS = 3 if BASE_GROUP.startswith("A") else 5
items = organizer_items(org, N_CLS)
if BASE_GROUP in GROUPS:
    pool = pd.read_csv(pool_path(RUNS))
    ext_pick = sample_external(RUNS, pool, BASE["train_frac"], BASE["data_seed"], DUP_THRESHOLD)
    ext_rows = external_rows(RUNS, WORK, EXTERNAL, ext_pick, BASE["max_side"])
    dets = json.load(open(f"{RUNS}/external/detections.json"))
    rows, st = group_external(ext_rows, dets, N_CLS, GROUPS[BASE_GROUP][1], CONF, LOW)
    print(st)
    items["train"] = items["train"] + rows
NAMES = {i: cls_names[i] for i in range(N_CLS)}
DATA = make_dataset(f"{WORK}/{BASE_GROUP}", items, NAMES)
BASE_RUN = f"{RUNS}/ab_classes/{BASE_GROUP}" if BASE_GROUP in ("A", "B") else f"{RUNS}/external/{BASE_GROUP}"
BASE_BEST = f"{BASE_RUN}/weights/best.pt"
assert os.path.exists(BASE_BEST), f"{BASE_BEST} not found: train {BASE_GROUP} first (notebook 02 or 03)"
""")
nb.md("""
## 3a. Input size: quick check without training

The same model is validated with the images resized to 640, 800 and 960. If a larger size scores clearly higher even though the model was trained at 640, training at that size (`img960`) is worth its cost. If it does not, that is **not** proof that a larger size is useless (the model never saw objects that large during training).
""")
nb.code("""
noise = load_noise(RUNS)
size_rows = {s: evaluate(BASE_BEST, DATA, cls_names, s, BASE["batch"]) for s in IMGSZ_CHECK}
size_res = pd.DataFrame.from_dict(size_rows, orient="index")
show(size_res, ["AP50-95 (3 scored)", "AP50 (3 scored)", "R (3 scored)"] + [f"AP50-95 {cls_names[c]}" for c in SCORED])
col = "AP50-95 (3 scored)"
for s in IMGSZ_CHECK[1:]:
    d = (size_res.loc[s, col] - size_res.loc[IMGSZ_CHECK[0], col]) * 100
    print(f"{s} vs {IMGSZ_CHECK[0]}: {d:+.2f} points -> {judge(d, noise)}")
print("If a larger size shows a real gain, add 'img960' to RUN and run section 4.")
""")
nb.md("""
## 4. Train the variants in `RUN`

- `wide`: the widest YOLO11 that fits `PARAM_BUDGET`, initialized from YOLO11s weights cut to size; same data, epochs and input size as the base run.
- `img960`: the base model trained at 960 (batch 16 to fit the T4's memory).
- augmentation variants: 40 epochs each, compared only with `aug_base`.
""")
nb.code("""
WIDTH, WIDE_PARAMS, WIDE_CFG = choose_width(PARAM_BUDGET, N_CLS, WORK)
common = dict(imgsz=BASE["imgsz"], batch=BASE["batch"], seed=0)
VARIANTS = {"wide": (None, BASE["epochs"], common),
            "img960": (BASE["model"], BASE["epochs"], dict(common, imgsz=BIG_IMGSZ, batch=BIG_BATCH)),
            **{k: (BASE["model"], AUG_EPOCHS, dict(common, **v)) for k, v in AUG_VARIANTS.items()}}
for v in RUN:
    model, epochs, kw = VARIANTS[v]
    if v == "wide":
        model = sliced_init(WIDE_CFG, WIDE_INIT, f"{DRIVE_OUT}/wide_init.pt") if WIDE_INIT else WIDE_CFG
    train_run(f"{DRIVE_OUT}/{v}", DATA, model, epochs, **kw)
""")
nb.md("## 5. Compare (full precision)\n\nEach variant against its reference: `wide` and `img960` against the base run, augmentation variants against `aug_base`.")
nb.code("""
IMGSZ_OF = {"base": BASE["imgsz"], "wide": BASE["imgsz"], "img960": BIG_IMGSZ, **{k: BASE["imgsz"] for k in AUG_VARIANTS}}
WEIGHTS = {"base": BASE_BEST, **{v: f"{DRIVE_OUT}/{v}/weights/best.pt" for v in VARIANTS}}
rows = {}
for v, w in WEIGHTS.items():
    if os.path.exists(w):
        rows[v] = evaluate(w, DATA, cls_names, IMGSZ_OF[v], BASE["batch"])
res = pd.DataFrame.from_dict(rows, orient="index")
show(res)
for v, ref in [("wide", "base"), ("img960", "base")] + [(k, "aug_base") for k in AUG_VARIANTS if k != "aug_base"]:
    if v in res.index and ref in res.index:
        d = (res.loc[v, col] - res.loc[ref, col]) * 100
        print(f"{v} vs {ref}: {d:+.2f} points -> {judge(d, noise)}")
if len(res):
    append_log(RUNS, res, "exp3_tuning", base_group=BASE_GROUP, imgsz_used=[IMGSZ_OF[v] for v in res.index], **BASE)
""")
nb.md("""
## 6. INT8: score and size of every candidate, measured like the server

Each candidate is exported to ONNX, its box decoding (constant anchor grid) is cut off (`predict.py` does it, saving ~0.4 MB), and the weights are quantized to INT8 (calibrated on training images, never on the validation images). Then the **submission's own `predict.py`** runs on every validation image, one image at a time at original resolution, and the detections are scored with **pycocotools**, exactly like the server (top 100 per image).

These mAP numbers are on the server's metric, so they differ a little from the Ultralytics numbers in sections 3a and 5 (different matching rules and detection limits). Compare INT8 with FP32 **within this table**. `ms/image` is measured on this Colab machine with all its CPU cores, not the server's 2 cores.

Scoring runs on the CPU (roughly 5–15 minutes per model). Results are saved to `int8_results.csv`, so finished candidates are not redone after a disconnect.
""")
nb.code("""
PREDICT_PY = f"{DRIVE_OUT}/predict.py"
open(PREDICT_PY, "w").write(PREDICT_SRC)
SERVER_NAMES = ["Fire", "Smoke", "Ground vehicle"] + [None] * (N_CLS - 3)   # B models: classes 3 and 4 are dropped
json.dump({"names": SERVER_NAMES}, open(f"{DRIVE_OUT}/predict_config.json", "w"))   # read by predict.py (same folder)
CODE_BYTES = len(PREDICT_SRC.encode()) + 300   # predict.py + predict_config.json in the submission
COCO_JSON, VAL_IMAGES = coco_ground_truth(DATA, f"{WORK}/val_coco.json")
calib_paths = [p for p, _ in random.Random(0).sample(org["train"], min(CALIB_N, len(org["train"])))]

CANDIDATES = {"base": (BASE_BEST, BASE["imgsz"])}
best_size = int(size_res[col].idxmax()) if "size_res" in globals() else BASE["imgsz"]
if best_size != BASE["imgsz"] and judge((size_res.loc[best_size, col] - size_res.loc[BASE["imgsz"], col]) * 100, noise) == "real difference":
    CANDIDATES[f"base@{best_size}"] = (BASE_BEST, best_size)
for v in ("wide", "img960"):
    if os.path.exists(WEIGHTS[v]):
        CANDIDATES[v] = (WEIGHTS[v], IMGSZ_OF[v])
int8_path = f"{DRIVE_OUT}/int8_results.csv"
done = pd.read_csv(int8_path, index_col=0) if os.path.exists(int8_path) else pd.DataFrame()
for name, (w, sz) in CANDIDATES.items():
    if name in done.index:
        continue
    fp32 = cut_decode(export_onnx(name, w, sz, WORK), f"{DRIVE_OUT}/{name}_fp32.onnx")
    int8 = quantize_int8(fp32, f"{DRIVE_OUT}/{name}_int8.onnx", calib_paths, PREDICT_PY)
    f = next(iter(score_like_server(fp32, PREDICT_PY, VAL_IMAGES, COCO_JSON).values()))
    q = next(iter(score_like_server(int8, PREDICT_PY, VAL_IMAGES, COCO_JSON).values()))
    size = os.path.getsize(int8)
    row = pd.DataFrame([{"weights": w, "imgsz": sz, "int8_file": int8, "bytes": size, "under_limit": size + CODE_BYTES < SIZE_LIMIT,
                         "FP32 mAP50-95": f["mAP50-95"], "INT8 mAP50-95": q["mAP50-95"],
                         "INT8 drop (points)": (f["mAP50-95"] - q["mAP50-95"]) * 100, "INT8 mAP50": q["mAP50"],
                         **{f"INT8 {k}": v for k, v in q.items() if k.startswith("AP50-95 ")}, "ms/image (Colab)": q["ms/image"],
                         **int8_report(int8, STARTING_KIT)}], index=[name])
    done = pd.concat([done, row])
    done.to_csv(int8_path)
print(done.drop(columns=["weights", "int8_file"]).to_string())
ok = done[done.under_limit]
FINAL = ok["INT8 mAP50-95"].idxmax() if len(ok) else None
print(f"\\nBest INT8 candidate under {SIZE_LIMIT:,} bytes (with predict.py): {FINAL}")
""")
nb.md("""
## 7. NMS IoU threshold for the final candidate

Boxes of the same class overlapping more than this are treated as duplicates. Too low merges neighbouring vehicles; too high leaves duplicate boxes (false positives). The INT8 model runs once; only the NMS step is repeated for each value. The confidence threshold stays very low (0.001): mAP ranks detections by score, so low-confidence boxes cost nothing, and the server keeps the top 100 per image anyway.
""")
nb.code("""
assert FINAL, "No candidate under the size limit"
iou_rows = score_like_server(done.loc[FINAL, "int8_file"], PREDICT_PY, VAL_IMAGES, COCO_JSON, ious=IOU_LIST)
iou_res = pd.DataFrame.from_dict(iou_rows, orient="index")
print((iou_res.drop(columns=["ms/image"]) * 100).round(2).to_string())
BEST_IOU = float(iou_res["mAP50-95"].idxmax())
print(f"Best NMS IoU for INT8 {FINAL}: {BEST_IOU}")
""")
nb.md("""
## 8. Submission folder and summary

Writes `RUNS/tuning/submission/` (`predict.py`, `predict_config.json`, `model.onnx`) and `submission.zip` next to it, then runs the starting kit's `check_submission.py` (the same checks and scoring code as the server) on 200 validation images. This small-experiment model is a test submission; the final model comes from the full-scale training, packed the same way.

`summary.json`: the settings to use for the full-scale training on Kaggle.
""")
nb.code("""
SUB = f"{DRIVE_OUT}/submission"
total = write_submission(SUB, done.loc[FINAL, "int8_file"], PREDICT_PY, {"names": SERVER_NAMES, "iou": BEST_IOU, "conf": 0.001})
print(f"{SUB}: {total:,} bytes (limit: strictly below {SIZE_LIMIT:,}) -> {'OK' if total < SIZE_LIMIT else 'TOO LARGE'}")
if os.path.exists(f"{STARTING_KIT}/check_submission.py"):
    sub_imgs = f"{WORK}/check_images"
    shutil.rmtree(sub_imgs, ignore_errors=True)
    os.makedirs(sub_imgs)
    gt = json.load(open(COCO_JSON))
    gt["images"] = gt["images"][:200]
    keep_ids = {im["id"] for im in gt["images"]}
    gt["annotations"] = [a for a in gt["annotations"] if a["image_id"] in keep_ids]
    for im in gt["images"]:
        os.link(f"{VAL_IMAGES}/{im['file_name']}", f"{sub_imgs}/{im['file_name']}")
    json.dump(gt, open(f"{WORK}/check_coco.json", "w"))
    r = subprocess.run([sys.executable, f"{STARTING_KIT}/check_submission.py", f"{SUB}.zip", "--images", sub_imgs,
                        "--coco", f"{WORK}/check_coco.json"], capture_output=True, text=True)
    print(r.stdout[-2500:], r.stderr[-1500:])
else:
    print(f"[warning] starting kit not found at {STARTING_KIT}: upload the folder there to run the official checks")

aug = {k: res.loc[k, col] for k in AUG_VARIANTS if k in res.index}
summary = dict(base_group=BASE_GROUP, final_candidate=FINAL, weights=CANDIDATES[FINAL][0], imgsz=CANDIDATES[FINAL][1],
               model="wide" if FINAL == "wide" else BASE["model"], wide_width=WIDTH if FINAL == "wide" else None,
               int8_file=done.loc[FINAL, "int8_file"], submission=SUB, submission_bytes=total,
               int8_map50_95_server_metric=float(iou_res.loc[BEST_IOU, "mAP50-95"]), nms_iou=BEST_IOU, conf=0.001,
               augmentation_scores=aug, seed_noise_points=noise)
json.dump(summary, open(f"{DRIVE_OUT}/summary.json", "w"), indent=2)
print(json.dumps(summary, indent=2))
append_log(RUNS, pd.DataFrame([{"mAP50-95 (server metric)": summary["int8_map50_95_server_metric"]}], index=[f"INT8 {FINAL}"]),
           "exp3_int8_final", imgsz_used=summary["imgsz"], nms_iou=BEST_IOU, submission_bytes=total, base_group=BASE_GROUP)
""")
nb.md("## Release the GPU\n\nWith `AUTO_DISCONNECT = True` the runtime is released once everything above has finished (use **Runtime → Run all** before leaving). Results and weights are on Drive and the printed output stays on this page; nothing is lost.")
nb.code("""
if IN_COLAB and AUTO_DISCONNECT:
    from google.colab import runtime
    print("All done: releasing the runtime.")
    runtime.unassign()
""")
nb.save(sys.argv[6])
