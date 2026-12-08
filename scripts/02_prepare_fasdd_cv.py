"""Prepare FASDD_CV: convert VOC (XML) annotations to YOLO and place everything under data/fasdd_cv/{train,val,test}/{images,labels}.

VOC is used instead of the bundled YOLO labels because the XML states the class name ("fire" / "smoke") directly,
so there is no need to guess the id order. The official split (train/val/test = 1/2 : 1/3 : 1/6) is kept.

FASDD only labels fire and smoke; vehicles are added later by 04_pseudo_label_vehicles.py.

FASDD file names carry a class prefix (Fire / Smoke / FireAndSmoke / NeitherFireNorSmoke);
the script cross-checks it against the annotation contents.

Usage:
    python scripts/02_prepare_fasdd_cv.py --src raw/FASDD_CV
"""
from __future__ import annotations

import argparse
import random
import re
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

from common import (
    CLASS_NAMES, NAME_TO_ID, PROJECT_ROOT, SPLIT_ALIASES, SPLITS, check_fire_is_warmer, class_warmth,
    clip_box, ensure_empty_output, iter_images, link_or_copy, out_dirs, split_from_path, write_yolo,
)

DATASET = "fasdd_cv"
PREFIX_RE = re.compile(r"^(FireAndSmoke|NeitherFireNorSmoke|Fire|Smoke)", re.IGNORECASE)
PREFIX_EXPECT = {  # prefix -> set of classes expected in the annotation
    "fireandsmoke": {"fire", "smoke"},
    "neitherfirenorsmoke": set(),
    "fire": {"fire"},
    "smoke": {"smoke"},
}


def find_voc_dir(src: Path) -> Path:
    cands = [d for d in src.rglob("*") if d.is_dir() and "voc" in d.name.lower()]
    # Prefer the directory with the most XML files; on a tie take the shallower one (so the train/val/test subdirs stay below it)
    cands = [(sum(1 for _ in d.rglob("*.xml")), -len(d.parts), d) for d in cands]
    cands = [c for c in cands if c[0] > 0]
    if not cands:
        raise SystemExit(f"No directory with VOC in its name containing .xml files was found under {src}; specify one with --voc-dir.")
    return max(cands, key=lambda c: (c[0], c[1]))[2]


def split_lists(voc_dir: Path) -> dict[str, str]:
    """Read split lists such as train.txt / val.txt / test.txt; return {file stem: split}."""
    result = {}
    for t in voc_dir.rglob("*.txt"):
        split = SPLIT_ALIASES.get(t.stem.lower())
        if split is None:
            continue
        for line in t.read_text().splitlines():
            line = line.strip()
            if line:
                result[Path(line).stem] = split
    return result


def parse_xml(xml_path: Path, img_path: Path):
    root = ET.parse(xml_path).getroot()
    size = root.find("size")
    W = H = 0
    if size is not None:
        W = int(float(size.findtext("width", "0") or 0))
        H = int(float(size.findtext("height", "0") or 0))
    if W <= 0 or H <= 0:
        with Image.open(img_path) as im:
            W, H = im.size
    objs = []
    for obj in root.iter("object"):
        name = (obj.findtext("name") or "").strip().lower()
        bb = obj.find("bndbox")
        if bb is None:
            continue
        x1, y1, x2, y2 = (float(bb.findtext(k, "0")) for k in ("xmin", "ymin", "xmax", "ymax"))
        objs.append((name, ((x1 + x2) / 2 / W, (y1 + y2) / 2 / H, (x2 - x1) / W, (y2 - y1) / H)))
    return objs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, type=Path, help="root directory of the extracted FASDD_CV dataset (contains images/ and annotations/)")
    ap.add_argument("--voc-dir", type=Path, help="VOC annotation directory (default: auto-detect)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true", help="overwrite an existing data/fasdd_cv")
    args = ap.parse_args()

    src = args.src if args.src.is_absolute() else PROJECT_ROOT / args.src
    if not src.is_dir():
        raise SystemExit(f"Directory not found: {src}")
    voc_dir = args.voc_dir or find_voc_dir(src)
    voc_dir = voc_dir if voc_dir.is_absolute() else PROJECT_ROOT / voc_dir
    print(f"[FASDD_CV] VOC annotation directory: {voc_dir}")
    ensure_empty_output(DATASET, args.overwrite)

    # 1. Index images by file stem
    img_index: dict[str, Path] = {}
    dup_stems = 0
    for img in iter_images(src):
        if voc_dir in img.parents:
            continue
        if img.stem in img_index:
            dup_stems += 1
            continue
        img_index[img.stem] = img
    if dup_stems:
        print(f"[warning] {dup_stems} images share a file name with another image; only the first one is kept.")

    # 2. Split: use directory names first, then split lists, otherwise random
    xmls = sorted(voc_dir.rglob("*.xml"))
    lists = split_lists(voc_dir)
    split_of = {}
    for x in xmls:
        split_of[x] = split_from_path(x, voc_dir) or lists.get(x.stem)
    missing = [x for x in xmls if split_of[x] is None]
    if missing and len(missing) == len(xmls):
        rnd = random.Random(args.seed)
        shuffled = xmls[:]
        rnd.shuffle(shuffled)
        n = len(shuffled)
        a, b = n // 2, n // 2 + n // 3
        for i, x in enumerate(shuffled):
            split_of[x] = "train" if i < a else ("val" if i < b else "test")
        print(f"[info] Official split not found; split randomly 1/2 : 1/3 : 1/6 (seed={args.seed}).")
    elif missing:
        print(f"[warning] {len(missing)} XML files are not in any split and were ignored.")
    else:
        print("[FASDD_CV] Using the official split.")

    # 3. Convert and write output
    stats = Counter()
    other_names = Counter()
    prefix_bad = []
    per_split = Counter()
    warm_pairs = []
    for x in xmls:
        split = split_of[x]
        if split is None:
            continue
        img = img_index.get(x.stem)
        if img is None:
            stats["XML files with no matching image"] += 1
            continue
        boxes = []
        names = set()
        for name, (cx, cy, w, h) in parse_xml(x, img):
            if name not in ("fire", "smoke"):
                other_names[name] += 1
                continue
            cb = clip_box(cx, cy, w, h)
            if cb is None:
                stats["boxes dropped (too small or out of bounds)"] += 1
                continue
            boxes.append((NAME_TO_ID[name], *cb))
            names.add(name)
            stats[f"{name} boxes"] += 1
        if not boxes:
            stats["background images (no boxes)"] += 1
        m = PREFIX_RE.match(img.stem)
        if m and names != PREFIX_EXPECT[m.group(1).lower()]:
            prefix_bad.append(img.name)
        img_dir, lab_dir = out_dirs(DATASET, split)
        dst_img = img_dir / f"{img.stem}{img.suffix.lower()}"
        link_or_copy(img, dst_img)
        write_yolo(lab_dir / f"{img.stem}.txt", boxes)
        per_split[split] += 1
        warm_pairs.append((dst_img, boxes))

    used = set(per_split)
    for split in SPLITS:
        print(f"  {split:5s}: {per_split[split]} images")
    for k, v in stats.items():
        print(f"  {k}: {v}")
    if other_names:
        print(f"  [warning] Skipped class names other than fire/smoke: {dict(other_names)}")
    n_xml_imgs = sum(per_split.values())
    print(f"  File-name prefix inconsistent with annotation: {len(prefix_bad)} images" + (f" (e.g. {prefix_bad[:5]})" if prefix_bad else ""))
    if n_xml_imgs and len(prefix_bad) / n_xml_imgs > 0.05:
        print("  [warning] Inconsistency rate exceeds 5%; spot-check with preview_labels.py.")
    orphan = len(img_index) - n_xml_imgs - stats["XML files with no matching image"]
    if orphan > 0:
        print(f"  [info] {orphan} images have no XML and were not included.")
    check_fire_is_warmer(class_warmth(warm_pairs, seed=args.seed), NAME_TO_ID["fire"], NAME_TO_ID["smoke"], "FASDD_CV converted labels")
    if not used:
        raise SystemExit("No images were written; check --src / --voc-dir.")
    print("Done -> data/fasdd_cv/")


if __name__ == "__main__":
    main()
