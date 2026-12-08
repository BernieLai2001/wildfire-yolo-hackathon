"""Prepare D-Fire: remap class ids and place everything under data/dfire/{train,val,test}/{images,labels}.

D-Fire only labels fire and smoke; vehicles are added later by 04_pseudo_label_vehicles.py.

D-Fire ships with YOLO labels, but its README does not state the class id order. By default 0=smoke, 1=fire is assumed,
and this is verified automatically by checking that fire boxes are redder than smoke boxes: if the check fails the script
stops, rather than silently writing wrong labels.

Usage:
    python scripts/01_prepare_dfire.py --src raw/dfire
    python scripts/01_prepare_dfire.py --src raw/dfire --map 0:fire,1:smoke   # if the check reports the mapping is swapped
"""
from __future__ import annotations

import argparse
import random
from collections import Counter, defaultdict
from pathlib import Path

from common import (
    CLASS_NAMES, FIRE_SMOKE, NAME_TO_ID, PROJECT_ROOT, SPLITS, carve_val, check_fire_is_warmer, class_warmth,
    clip_box, ensure_empty_output, iter_images, link_or_copy, out_dirs, parse_mapping, read_yolo,
    split_from_path, write_yolo,
)

DATASET = "dfire"


def find_label(img: Path, txt_index: dict[str, list[Path]]) -> Path | None:
    parts = list(img.parts)
    if "images" in parts:
        i = len(parts) - 1 - parts[::-1].index("images")
        cand = Path(*parts[:i], "labels", *parts[i + 1:]).with_suffix(".txt")
        if cand.exists():
            return cand
    cand = img.with_suffix(".txt")
    if cand.exists():
        return cand
    hits = txt_index.get(img.stem, [])
    return hits[0] if len(hits) == 1 else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, type=Path, help="root directory of the extracted D-Fire dataset")
    ap.add_argument("--map", default="0:smoke,1:fire", help="mapping from source ids to class names (default: 0:smoke,1:fire)")
    ap.add_argument("--val-frac", type=float, default=0.1, help="fraction of train to carve out as val when there is no val split")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--force", action="store_true", help="write output even if the class check fails")
    ap.add_argument("--overwrite", action="store_true", help="overwrite an existing data/dfire")
    args = ap.parse_args()

    src = args.src if args.src.is_absolute() else PROJECT_ROOT / args.src
    if not src.is_dir():
        raise SystemExit(f"Directory not found: {src}")
    mapping = parse_mapping(args.map)
    if sorted(mapping.values()) != sorted(NAME_TO_ID[n] for n in FIRE_SMOKE):
        raise SystemExit(f"--map must cover exactly fire and smoke: {args.map}")
    ensure_empty_output(DATASET, args.overwrite)

    # 1. Collect images and their label files
    txt_index: dict[str, list[Path]] = defaultdict(list)
    for t in src.rglob("*.txt"):
        txt_index[t.stem].append(t)
    items = []  # (split or None, img, label or None)
    for img in iter_images(src):
        items.append((split_from_path(img, src), img, find_label(img, txt_index)))
    if not items:
        raise SystemExit(f"No images found under {src}")

    # 2. Read labels and count source class ids
    stats = Counter()
    raw_ids = Counter()
    parsed = []
    for split, img, lab in items:
        if lab is None:
            stats["no label file (treated as background)"] += 1
            boxes = []
        else:
            boxes = read_yolo(lab)
        for b in boxes:
            raw_ids[b[0]] += 1
        parsed.append((split, img, boxes))
    print(f"[D-Fire] {len(parsed)} images; source class ids and box counts: {dict(sorted(raw_ids.items()))}")
    unknown = set(raw_ids) - set(mapping)
    if unknown:
        raise SystemExit(f"Labels contain class ids not covered by --map: {sorted(unknown)}")

    # 3. Verify mapping direction
    inv = {v: k for k, v in mapping.items()}
    warmth = class_warmth([(img, b) for _, img, b in parsed], seed=args.seed)
    ok = check_fire_is_warmer(warmth, inv[NAME_TO_ID["fire"]], inv[NAME_TO_ID["smoke"]], f"D-Fire source labels (--map {args.map})")
    if not ok and not args.force:
        flipped = ",".join(f"{k}:{'smoke' if CLASS_NAMES[v] == 'fire' else 'fire'}" for k, v in sorted(mapping.items()))
        raise SystemExit(
            f"\nStopped; no files were written. Inspect the labels visually with preview_labels.py first, then:\n"
            f"  if the mapping really is swapped:  --map {flipped}\n"
            f"  if you confirm it is correct:      add --force")

    # 4. Split
    by_split: dict[str, list] = defaultdict(list)
    no_split = [p for p in parsed if p[0] is None]
    for p in parsed:
        if p[0] is not None:
            by_split[p[0]].append(p)
    if no_split and not by_split:
        rnd = random.Random(args.seed)
        rnd.shuffle(no_split)
        n = len(no_split)
        a, b = int(n * 0.8), int(n * 0.9)
        by_split = {"train": no_split[:a], "val": no_split[a:b], "test": no_split[b:]}
        print(f"[info] No train/val/test directories found; split randomly 8:1:1 (seed={args.seed}).")
    elif no_split:
        print(f"[warning] {len(no_split)} images are not under any train/val/test directory and were ignored.")
    carve_val(by_split, args.val_frac, args.seed)

    # 5. Write output
    for split in SPLITS:
        img_dir, lab_dir = out_dirs(DATASET, split)
        used = set()
        for _, img, boxes in by_split.get(split, []):
            name = img.stem
            k = 1
            while name in used:
                name = f"{img.stem}__{k}"
                k += 1
            used.add(name)
            new = []
            for c, x, y, w, h in boxes:
                cb = clip_box(x, y, w, h)
                if cb is None:
                    stats["boxes dropped (too small or out of bounds)"] += 1
                    continue
                new.append((mapping[c], *cb))
                stats[f"{CLASS_NAMES[mapping[c]]} boxes"] += 1
            if not new:
                stats["background images (no boxes)"] += 1
            link_or_copy(img, img_dir / f"{name}{img.suffix.lower()}")
            write_yolo(lab_dir / f"{name}.txt", new)
        print(f"  {split:5s}: {len(by_split.get(split, []))} images")
    for k, v in stats.items():
        print(f"  {k}: {v}")
    print("Done -> data/dfire/")


if __name__ == "__main__":
    main()
