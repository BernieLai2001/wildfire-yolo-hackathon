"""Add "ground vehicle" pseudo-labels to the external datasets (D-Fire, FASDD_CV) using a COCO-pretrained YOLO.

Why: these two datasets only label fire and smoke; vehicles in the images are unlabeled.
Training on them as-is would teach the model to treat vehicles as background, which
contradicts the organizers' data, where vehicles must be boxed.

Rules:
  * vehicle detections with confidence >= --conf -> written as ground vehicle boxes
  * confidence in [--low, --conf) -> "ambiguous": the image may contain a vehicle, but we
    are not sure; by default these are only logged. With --drop-ambiguous, such training
    images are moved to data/_removed_ambiguous/ so that unlabeled vehicles do not leak
    into training (val/test sets are left untouched).
  * which COCO classes count as ground vehicle is set by --coco-classes (default
    car,motorcycle,bus,truck). Once the organizers confirm their definition of
    ground vehicle, add bicycle, train, etc. as needed.

Safe to re-run: on the first run the original labels are backed up to labels_nopseudo/
in each split, and every later run regenerates from that backup, so boxes never pile up.

--mode drop (comparison experiment, option C): instead of writing vehicle boxes, move every
training image with a vehicle detection (confident or ambiguous) to data/_removed_vehicle/.
To switch back to label mode afterwards, first regenerate both datasets with 01/02 using --overwrite.

Details are written to data/_pseudo/<dataset>_vehicles.csv; sort by confidence and
spot-check with preview_labels.py.

Usage:
    python scripts/04_pseudo_label_vehicles.py                       # default yolo11x.pt; weights are downloaded automatically on first run
    python scripts/04_pseudo_label_vehicles.py --conf 0.4 --coco-classes car,truck,bus,motorcycle,bicycle
"""
from __future__ import annotations

import argparse
import csv
import shutil
from collections import Counter
from pathlib import Path

from common import (
    DATA_DIR, IMG_EXTS, NAME_TO_ID, SPLITS, VEHICLE, clip_box, move_sample, read_yolo, write_yolo,
)

PSEUDO_DIR = DATA_DIR / "_pseudo"
AMBIG_DIR = DATA_DIR / "_removed_ambiguous"
VEHICLE_DIR = DATA_DIR / "_removed_vehicle"


def pick_device() -> str:
    import torch
    if torch.cuda.is_available():
        return "0"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def make_detector(model_name: str, imgsz: int, low: float, coco_classes: list[str], device: str | None, batch: int):
    """Return a function detect(paths) -> one list per image of [(coco_class_name, x1, y1, x2, y2 (normalized), conf)]."""
    from ultralytics import YOLO

    model = YOLO(model_name)
    name_to_coco = {v: k for k, v in model.names.items()}
    missing = [c for c in coco_classes if c not in name_to_coco]
    if missing:
        raise SystemExit(f"The model does not have these classes: {missing}; available: {sorted(name_to_coco)}")
    ids = [name_to_coco[c] for c in coco_classes]
    device = device or pick_device()
    print(f"[pseudo-label] model {model_name}, imgsz={imgsz}, device={device}, classes {coco_classes}")

    def detect(paths: list[Path]):
        out = []
        for r in model.predict([str(p) for p in paths], imgsz=imgsz, conf=low, classes=ids, device=device,
                               batch=batch, stream=True, verbose=False):
            dets = []
            for (x1, y1, x2, y2), c, s in zip(r.boxes.xyxyn.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist()):
                dets.append((model.names[int(c)], x1, y1, x2, y2, float(s)))
            out.append(dets)
        return out

    return detect


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=["dfire", "fasdd_cv"], help="datasets to add vehicle labels to")
    ap.add_argument("--model", default="yolo11x.pt", help="COCO-pretrained weights; used only for labeling, so the 6 MB limit does not apply")
    ap.add_argument("--coco-classes", default="car,motorcycle,bus,truck", help="COCO classes that count as ground vehicle")
    ap.add_argument("--conf", type=float, default=0.5, help="detections with confidence >= this are written as labels")
    ap.add_argument("--low", type=float, default=0.25, help="detections with confidence in [low, conf) are logged as ambiguous")
    ap.add_argument("--imgsz", type=int, default=1280, help="inference size; larger values find small, distant vehicles")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default=None, help="default: auto-select cuda > mps > cpu")
    ap.add_argument("--mode", choices=("label", "drop"), default="label",
                    help="label = add vehicle pseudo-labels (option B); drop = move training images containing vehicles out entirely (option C)")
    ap.add_argument("--drop-ambiguous", action="store_true", help="in label mode, move images that have only ambiguous detections out of the training data")
    ap.add_argument("--chunk", type=int, default=256, help="number of images sent to the detector per call")
    args = ap.parse_args()
    if not 0 < args.low <= args.conf <= 1:
        raise SystemExit("Requires 0 < --low <= --conf <= 1")

    vid = NAME_TO_ID[VEHICLE]
    coco_classes = [c.strip() for c in args.coco_classes.split(",") if c.strip()]
    detect = make_detector(args.model, args.imgsz, args.low, coco_classes, args.device, args.batch)
    PSEUDO_DIR.mkdir(parents=True, exist_ok=True)

    for ds in args.datasets:
        jobs = []  # (split, img, original label path, output label path)
        bases = [DATA_DIR / ds / s for s in SPLITS if (DATA_DIR / ds / s / "images").is_dir()]
        if not bases:
            print(f"[warning] No images under data/{ds}; skipping.")
            continue
        # Check first (labels/ if there is no backup yet, otherwise the backup) that it has no vehicle labels of its own
        already = 0
        for base in bases:
            src = base / "labels_nopseudo" if (base / "labels_nopseudo").exists() else base / "labels"
            already += sum(1 for t in src.glob("*.txt") if any(b[0] == vid for b in read_yolo(t)))
        if already:
            raise SystemExit(f"The original labels of data/{ds} already have {already} images containing {VEHICLE} boxes, "
                             "so this dataset already labels vehicles and should not get pseudo-labels. Remove it from --datasets.")
        for base in bases:
            split = base.name
            lab, orig = base / "labels", base / "labels_nopseudo"
            if not orig.exists():
                shutil.copytree(lab, orig)
                print(f"[{ds}/{split}] Original labels backed up to {orig.relative_to(DATA_DIR)}")
            for img in sorted((base / "images").iterdir()):
                if img.suffix.lower() in IMG_EXTS:
                    jobs.append((split, img, orig / f"{img.stem}.txt", lab / f"{img.stem}.txt"))

        stats, per_cls = Counter(), Counter()
        ambiguous_only, with_vehicle = [], []
        log = PSEUDO_DIR / f"{ds}_vehicles.csv"
        with log.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["split", "image", "coco_class", "conf", "x1", "y1", "x2", "y2", "status"])
            for i in range(0, len(jobs), args.chunk):
                part = jobs[i:i + args.chunk]
                for (split, img, orig, out), dets in zip(part, detect([j[1] for j in part])):
                    boxes = read_yolo(orig)
                    kept = amb = 0
                    for name, x1, y1, x2, y2, conf in dets:
                        status = "kept" if conf >= args.conf else "ambiguous"
                        w.writerow([split, img.name, name, f"{conf:.3f}", f"{x1:.4f}", f"{y1:.4f}", f"{x2:.4f}", f"{y2:.4f}", status])
                        if status == "ambiguous":
                            amb += 1
                            continue
                        cb = clip_box((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1)
                        if cb:
                            boxes.append((vid, *cb))
                            kept += 1
                            per_cls[name] += 1
                    if args.mode == "drop":
                        boxes = read_yolo(orig)  # do not write vehicle boxes
                        if (kept or amb) and split == "train":
                            with_vehicle.append((split, img))
                    write_yolo(out, boxes)
                    stats["images"] += 1
                    stats["images with vehicle boxes"] += kept > 0
                    stats["vehicle boxes"] += kept
                    stats["images with ambiguous detections"] += amb > 0
                    if amb and not kept and split == "train":  # val/test sets are left untouched
                        ambiguous_only.append((split, img))
                print(f"  [{ds}] {min(i + args.chunk, len(jobs))}/{len(jobs)}")

        print(f"\n[{ds}] Results:")
        for k, v in stats.items():
            print(f"  {k}: {v}")
        print(f"  Per COCO class: {dict(per_cls)}")
        if args.mode == "drop":
            for split, img in with_vehicle:
                move_sample(img, VEHICLE_DIR / ds / split)
            print(f"  [drop mode] {len(with_vehicle)} training images with vehicle detections moved to {VEHICLE_DIR / ds} (no vehicle boxes written)")
            print(f"  Details: {log}")
            continue
        print(f"  Training images with only ambiguous detections and no confident vehicle: {len(ambiguous_only)}")
        if args.drop_ambiguous and ambiguous_only:
            for split, img in ambiguous_only:
                move_sample(img, AMBIG_DIR / ds / split)
            print(f"  Moved to {AMBIG_DIR / ds}")
        print(f"  Details: {log}")


if __name__ == "__main__":
    main()
