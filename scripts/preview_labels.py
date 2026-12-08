"""Randomly sample a few images, draw their label boxes and tile them into one contact sheet,
to visually check that the class ids are correct.

Each box shows the raw class id from the label file, colored by id (0 = red, 1 = blue,
others = green). For example, when viewing raw D-Fire, if boxes marked 0 surround flames,
then 0 = fire.

Usage:
    python scripts/preview_labels.py --images raw/dfire/train/images
    python scripts/preview_labels.py --images data/fasdd_cv/train/images -n 24
Output: previews/<directory name>.jpg
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

from PIL import Image, ImageDraw

from common import PROJECT_ROOT, iter_images, read_yolo

COLORS = {0: (255, 40, 40), 1: (40, 120, 255)}
TILE = 320


def label_for(img: Path) -> Path:
    parts = list(img.parts)
    if "images" in parts:
        i = len(parts) - 1 - parts[::-1].index("images")
        cand = Path(*parts[:i], "labels", *parts[i + 1:]).with_suffix(".txt")
        if cand.exists():
            return cand
    return img.with_suffix(".txt")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True, type=Path)
    ap.add_argument("-n", type=int, default=16, help="number of images to sample (only images with boxes are picked)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    d = args.images if args.images.is_absolute() else PROJECT_ROOT / args.images
    imgs = list(iter_images(d))
    random.Random(args.seed).shuffle(imgs)
    picked = []
    for img in imgs:
        boxes = read_yolo(label_for(img))
        if boxes:
            picked.append((img, boxes))
        if len(picked) == args.n:
            break
    if not picked:
        raise SystemExit(f"{d}: no images with boxes found")

    cols = 4
    rows = (len(picked) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * TILE, rows * TILE), "white")
    for k, (img, boxes) in enumerate(picked):
        with Image.open(img) as im:
            im = im.convert("RGB")
            im.thumbnail((TILE, TILE))
        draw = ImageDraw.Draw(im)
        W, H = im.size
        for c, x, y, w, h in boxes:
            col = COLORS.get(c, (40, 200, 40))
            xy = ((x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H)
            draw.rectangle(xy, outline=col, width=3)
            draw.rectangle((xy[0], xy[1], xy[0] + 14, xy[1] + 14), fill=col)
            draw.text((xy[0] + 3, xy[1] + 1), str(c), fill="white")
        sheet.paste(im, ((k % cols) * TILE, (k // cols) * TILE))

    out = PROJECT_ROOT / "previews" / f"{d.parent.parent.name}_{d.parent.name}.jpg"
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, quality=90)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()
