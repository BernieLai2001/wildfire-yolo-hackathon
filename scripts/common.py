"""Utility functions shared by all scripts.

Class definitions are maintained only in configs/classes.txt (currently: 0=fire, 1=smoke, 2=ground vehicle).
"""
from __future__ import annotations

import os
import random
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

# Set the WILDFIRE_ROOT environment variable to use a different project root (e.g. for testing)
PROJECT_ROOT = Path(os.environ.get("WILDFIRE_ROOT", Path(__file__).resolve().parent.parent))
DATA_DIR = PROJECT_ROOT / "data"
# pHash cache shared by 00_link_organizer.py (seeds it from manifest.csv) and 03_dedup.py.
# Rows: path relative to data/, file size, mtime, hash (hex).
PHASH_CACHE = DATA_DIR / "_cache" / "phash.csv"

CLASSES_FILE = PROJECT_ROOT / "configs" / "classes.txt"


def load_classes(path: Path = CLASSES_FILE) -> dict[int, str]:
    names = [l.strip().lower() for l in path.read_text().splitlines() if l.strip() and not l.lstrip().startswith("#")]
    if len(set(names)) != len(names):
        raise SystemExit(f"{path} contains duplicate class names")
    return dict(enumerate(names))


CLASS_NAMES = load_classes()
NAME_TO_ID = {v: k for k, v in CLASS_NAMES.items()}
VEHICLE = "ground vehicle"
FIRE_SMOKE = ("fire", "smoke")
for _n in (*FIRE_SMOKE, VEHICLE):
    if _n not in NAME_TO_ID:
        raise SystemExit(f"{CLASSES_FILE} is missing class {_n!r} (scripts look up classes by name)")

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
SPLITS = ("train", "val", "test")
SPLIT_ALIASES = {
    "train": "train", "training": "train",
    "val": "val", "valid": "val", "validation": "val",
    "test": "test", "testing": "test",
}


# ---------------------------------------------------------------- files
def iter_images(root: Path):
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.suffix.lower() in IMG_EXTS and not p.name.startswith("."):
            yield p


def split_from_path(path: Path, root: Path) -> str | None:
    """Infer the split from directory names in the path (train/val/test and their aliases)."""
    for part in path.relative_to(root).parts[:-1]:
        s = SPLIT_ALIASES.get(part.lower())
        if s:
            return s
    return None


LINK_MODES_USED: set[str] = set()


def link_or_copy(src: Path, dst: Path) -> None:
    """Place an image in the organized output directory, avoiding copies where possible:
    1. Hard link: works on the same filesystem and uses no extra space.
    2. Symbolic link: also works across filesystems, e.g. Kaggle's read-only /kaggle/input -> /kaggle/working.
    3. Only if both fail is the file actually copied.
    The original image is never modified or deleted; deleting the organized directory only removes the links."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    for mode in ("hardlink", "symlink", "copy"):
        try:
            if mode == "hardlink":
                os.link(src, dst)
            elif mode == "symlink":
                os.symlink(Path(src).resolve(), dst)
            else:
                shutil.copy2(src, dst)
        except OSError:
            continue
        if mode not in LINK_MODES_USED:
            LINK_MODES_USED.add(mode)
            print(f"[info] Image placement mode: { {'hardlink': 'hard link', 'symlink': 'symbolic link', 'copy': 'copy (uses extra disk space)'}[mode] }")
        return
    raise OSError(f"Could not place {src} -> {dst}")


def discover_datasets() -> list[str]:
    """All organized datasets under data/ (those with train/val/test subdirectories; directories starting with _ are skipped)."""
    if not DATA_DIR.is_dir():
        return []
    return sorted(d.name for d in DATA_DIR.iterdir()
                  if d.is_dir() and not d.name.startswith("_") and any((d / s / "images").is_dir() for s in SPLITS))


def out_dirs(dataset: str, split: str) -> tuple[Path, Path]:
    base = DATA_DIR / dataset / split
    return base / "images", base / "labels"


def move_sample(img: Path, dst_root: Path) -> None:
    """Move an image and its labels (labels/, plus labels_nopseudo/ left by the pseudo-labeling script) to dst_root/{images,labels,...}/."""
    (dst_root / "images").mkdir(parents=True, exist_ok=True)
    shutil.move(str(img), dst_root / "images" / img.name)
    for sub in ("labels", "labels_nopseudo"):
        lab = img.parent.parent / sub / f"{img.stem}.txt"
        if lab.exists():
            (dst_root / sub).mkdir(parents=True, exist_ok=True)
            shutil.move(str(lab), dst_root / sub / lab.name)


def ensure_empty_output(dataset: str, overwrite: bool) -> None:
    target = DATA_DIR / dataset
    if target.exists() and any(target.iterdir()):
        if not overwrite:
            raise SystemExit(f"Output directory already exists and is not empty: {target}\nPass --overwrite to regenerate it.")
        shutil.rmtree(target)


def carve_val(stems_by_split: dict[str, list], frac: float, seed: int) -> None:
    """If the dataset has no val split, randomly carve a fraction of train out as val."""
    if stems_by_split.get("val"):
        return
    train = stems_by_split["train"]
    rnd = random.Random(seed)
    rnd.shuffle(train)
    n_val = int(round(len(train) * frac))
    stems_by_split["val"] = train[:n_val]
    stems_by_split["train"] = train[n_val:]
    print(f"[info] No val split found; randomly moved {n_val} images ({frac:.0%}, seed={seed}) from train to val.")


# ---------------------------------------------------------------- labels
def read_yolo(path: Path) -> list[tuple[int, float, float, float, float]]:
    boxes = []
    if not path.exists():
        return boxes
    for line in path.read_text().splitlines():
        parts = line.split()
        if not parts:
            continue
        if len(parts) != 5:
            raise ValueError(f"{path}: cannot parse line {line!r}")
        c = int(float(parts[0]))
        x, y, w, h = map(float, parts[1:])
        boxes.append((c, x, y, w, h))
    return boxes


def write_yolo(path: Path, boxes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n" for c, x, y, w, h in boxes))


def clip_box(x, y, w, h):
    """Clip a YOLO box to [0,1]; return None if the clipped box is too small."""
    x1, y1 = max(0.0, x - w / 2), max(0.0, y - h / 2)
    x2, y2 = min(1.0, x + w / 2), min(1.0, y + h / 2)
    if x2 - x1 < 1e-4 or y2 - y1 < 1e-4:
        return None
    return (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1


def parse_mapping(text: str) -> dict[int, int]:
    """'0:smoke,1:fire' -> {source id: unified id}"""
    mapping = {}
    for item in text.split(","):
        src, name = item.split(":")
        name = name.strip().lower()
        if name not in NAME_TO_ID:
            raise SystemExit(f"Unknown class name {name!r}; must be one of {list(NAME_TO_ID)}")
        mapping[int(src)] = NAME_TO_ID[name]
    return mapping


# ---------------------------------------------------------------- class-order sanity check
def box_warmth(img_path: Path, boxes, max_boxes: int = 5) -> list[tuple[int, float]]:
    """Per-box "warmth" = mean(R) - mean(B). Fire is clearly red/yellow; smoke is grey/white or bluish."""
    out = []
    with Image.open(img_path) as im:
        im = im.convert("RGB")
        W, H = im.size
        for c, x, y, w, h in boxes[:max_boxes]:
            box = (int((x - w / 2) * W), int((y - h / 2) * H), int((x + w / 2) * W), int((y + h / 2) * H))
            if box[2] - box[0] < 4 or box[3] - box[1] < 4:
                continue
            crop = np.asarray(im.crop(box).resize((32, 32)), dtype=np.float32)
            out.append((c, float(crop[..., 0].mean() - crop[..., 2].mean())))
    return out


def class_warmth(pairs, sample: int = 400, seed: int = 0) -> dict[int, tuple[float, int]]:
    """pairs: [(image path, boxes)]; box class ids may be the original ids. Returns {class: (mean warmth, box count)}."""
    pairs = [p for p in pairs if p[1]]
    random.Random(seed).shuffle(pairs)
    vals = defaultdict(list)
    for img, boxes in pairs[:sample]:
        try:
            for c, v in box_warmth(img, boxes):
                vals[c].append(v)
        except OSError:
            continue
    return {c: (float(np.mean(v)), len(v)) for c, v in vals.items()}


def check_fire_is_warmer(warmth: dict, fire_id, smoke_id, label: str, margin: float = 5.0) -> bool:
    """Fire boxes should be clearly "warmer" than smoke boxes. If not, the class mapping is most likely swapped."""
    print(f"[class check] {label}: mean (R-B) inside boxes")
    for c, (v, n) in sorted(warmth.items()):
        print(f"    class {c}: {v:+.1f}   ({n} boxes)")
    if fire_id not in warmth or smoke_id not in warmth:
        print("    [warning] One of the classes is missing from the sample; cannot check.")
        return True
    ok = warmth[fire_id][0] - warmth[smoke_id][0] > margin
    print("    Result: " + ("fire is warmer than smoke, mapping looks correct ✓" if ok else "fire is NOT warmer than smoke, mapping is likely swapped ✗"))
    return ok
