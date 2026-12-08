"""Demo images for the presentation: the submission (predict.py + model.onnx, exactly as the server runs it) on held-out
organizer validation images, which no model was trained on. Draws predicted boxes with class and score (thick,
coloured) and the ground truth (thin, white), and writes a table that helps to pick a good detection and a mistake.
    python demo.py [submission folder, default ~/wildfire_runs_hpc/export/submission] [n images, default 40]
Output: ~/wildfire_runs_hpc/demo/*.jpg, demo_images.csv and demo.zip (download it from OnDemand Files)."""
import csv, importlib.util, json, os, random, sys, zipfile
import cv2
import numpy as np

HOME = os.path.expanduser("~")
SUB = sys.argv[1] if len(sys.argv) > 1 else f"{HOME}/wildfire_runs_hpc/export/submission"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 40
SCRATCH = os.environ.get("WILDFIRE_SCRATCH", f"/scratch/{os.environ.get('USER', '')}/wildfire")
VAL = f"{SCRATCH}/export/valset"
OUT = f"{HOME}/wildfire_runs_hpc/demo"
SHOW = 0.30                                # boxes drawn from this score on (the server keeps all; this is for display)
COLORS = {"Fire": (40, 40, 255), "Smoke": (255, 160, 40), "Ground vehicle": (40, 200, 40)}   # BGR

spec = importlib.util.spec_from_file_location("predict", f"{SUB}/predict.py")
pred = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pred)
model = pred.load_model(f"{SUB}/model.onnx")

gt = json.load(open(f"{VAL}/val_coco.json"))
cat = {c["id"]: c["name"] for c in gt["categories"]}
boxes = {}
for a in gt["annotations"]:
    boxes.setdefault(a["image_id"], []).append((cat[a["category_id"]], a["bbox"]))
by_class = {n: [im for im in gt["images"] if any(c == n for c, _ in boxes.get(im["id"], []))] for n in COLORS}
rng = random.Random(0)
pick, seen = [], set()
for n in COLORS:   # a third of the images for each class, then fill up with random ones (backgrounds included)
    for im in rng.sample(by_class[n], min(N // 4, len(by_class[n]))):
        if im["id"] not in seen:
            pick.append(im); seen.add(im["id"])
rest = [im for im in gt["images"] if im["id"] not in seen]
pick += rng.sample(rest, max(0, N - len(pick)))


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


os.makedirs(OUT, exist_ok=True)
rows = []
for k, im in enumerate(pick):
    bgr = cv2.imread(f"{VAL}/val/images/{im['file_name']}")
    det = [d for d in pred.predict(model, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)) if d["score"] >= SHOW]
    g = [(c, [x, y, x + w, y + h]) for c, (x, y, w, h) in boxes.get(im["id"], [])]
    t = max(2, round(max(bgr.shape[:2]) / 400))
    for c, b in g:
        cv2.rectangle(bgr, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (255, 255, 255), 1)
    for d in det:
        b = [int(v) for v in d["box"]]
        cv2.rectangle(bgr, (b[0], b[1]), (b[2], b[3]), COLORS[d["label"]], t)
        txt = f"{d['label']} {d['score']:.2f}"
        fs = 0.5 * t
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, fs, max(1, t // 2))
        cv2.rectangle(bgr, (b[0], max(0, b[1] - th - 6)), (b[0] + tw + 4, b[1]), COLORS[d["label"]], -1)
        cv2.putText(bgr, txt, (b[0] + 2, b[1] - 4), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), max(1, t // 2))
    hit = sum(any(d["label"] == c and iou(d["box"], b) >= 0.5 for d in det) for c, b in g)
    false = sum(not any(d["label"] == c and iou(d["box"], b) >= 0.5 for c, b in g) for d in det)
    name = f"{k:02d}_{os.path.splitext(im['file_name'])[0][6:60]}.jpg"
    cv2.imwrite(f"{OUT}/{name}", bgr, [cv2.IMWRITE_JPEG_QUALITY, 88])
    rows.append({"file": name, "source_image": im["file_name"], "width": im["width"], "height": im["height"],
                 **{f"gt {n}": sum(c == n for c, _ in g) for n in COLORS}, "detections shown": len(det),
                 "gt found (IoU 0.5)": hit, "gt missed": len(g) - hit, "false detections": false})
    print(rows[-1], flush=True)
with open(f"{OUT}/demo_images.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader(); w.writerows(rows)
with zipfile.ZipFile(f"{OUT}.zip", "w") as z:
    for fn in sorted(os.listdir(OUT)):
        z.write(f"{OUT}/{fn}", f"demo/{fn}")
print(f"Done: {len(rows)} images -> {OUT}.zip ({os.path.getsize(OUT + '.zip') / 1e6:.1f} MB)")
