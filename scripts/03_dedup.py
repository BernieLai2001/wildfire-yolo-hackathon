"""Cross-dataset deduplication: stop the same image from appearing both in dataset A's
training set and in dataset B's val/test set, which would inflate mAP.

Method: compute a perceptual hash (pHash, 64-bit) for every image; two images whose
Hamming distance is <= the threshold are treated as the same image (this catches resized
and re-compressed copies). Whenever a training image duplicates any val/test image, that
training image (together with its label file) is moved to data/_removed_dups/ rather
than deleted. Val and test sets are never touched.

Datasets under data/ are discovered automatically (once the organizers' data arrives,
put it under data/<name>/ and it will be included in deduplication).
It also prints an overlap report: for every pair of datasets, how many images of the smaller one
(any split) also appear in the other one (any split). Use it to see whether an external dataset is
already contained in the organizer data, in which case adding it brings little new.

The organizer's training images are never removed (--keep-train, default: organizer): they are the
data closest to the hidden test set. An organizer training image that duplicates an external val/test
image is reported only; that external val/test set is then slightly optimistic.

By default only cross-dataset duplicates are checked (e.g. D-Fire train vs FASDD val/test,
external train sets vs the organizers' val set), so each dataset's official split stays
unchanged and its test results remain comparable with published papers.
Pass --scope all to also check for duplicates within the same dataset.

Usage:
    python scripts/03_dedup.py --dry-run       # report only, move nothing
    python scripts/03_dedup.py                 # actually move files
"""
from __future__ import annotations

import argparse
import csv
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import imagehash
import numpy as np
from PIL import Image
from tqdm import tqdm

from common import DATA_DIR, IMG_EXTS, PHASH_CACHE, SPLITS, discover_datasets, move_sample

DATASETS = discover_datasets()
CACHE = PHASH_CACHE
REMOVED = DATA_DIR / "_removed_dups"

if hasattr(np, "bitwise_count"):
    def popcount(a):
        return np.bitwise_count(a)
else:
    _TABLE = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)

    def popcount(a):
        return _TABLE[a.view(np.uint8).reshape(*a.shape, 8)].sum(-1)


def phash_one(path: str) -> tuple[str, str]:
    # Must stay identical to phash_hex() in notebooks/01_colab_organizer_to_kaggle.ipynb, whose hashes
    # are reused through the cache (seeded by 00_link_organizer.py).
    try:
        with Image.open(path) as im:
            return path, str(imagehash.phash(im.convert("RGB")))
    except OSError:
        return path, ""


def collect():
    rows = []  # (dataset, split, image path)
    for ds in DATASETS:
        for split in SPLITS:
            d = DATA_DIR / ds / split / "images"
            if d.is_dir():
                rows += [(ds, split, p) for p in sorted(d.iterdir()) if p.suffix.lower() in IMG_EXTS]
    return rows


def load_hashes(paths: list[Path], workers: int) -> dict[Path, int]:
    cache = {}
    if CACHE.exists():
        with CACHE.open() as f:
            for rel, size, mtime, h in csv.reader(f):
                cache[rel] = (int(size), float(mtime), h)
    out, todo = {}, []
    for p in paths:
        st = p.stat()
        c = cache.get(str(p.relative_to(DATA_DIR)))
        if c and c[0] == st.st_size and c[1] == st.st_mtime and c[2]:
            out[p] = c[2]
        else:
            todo.append(p)
    if todo:
        with ProcessPoolExecutor(workers) as ex:
            for path, h in tqdm(ex.map(phash_one, map(str, todo), chunksize=64), total=len(todo), desc="Computing pHash"):
                out[Path(path)] = h
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        with CACHE.open("w", newline="") as f:
            w = csv.writer(f)
            for p, h in out.items():
                st = p.stat()
                w.writerow([str(p.relative_to(DATA_DIR)), st.st_size, st.st_mtime, h])
    bad = [p for p, h in out.items() if not h]
    if bad:
        print(f"[warning] {len(bad)} images could not be read and are skipped for deduplication: {[str(b) for b in bad[:5]]}")
    return {p: int(h, 16) for p, h in out.items() if h}


def nearest(query: np.ndarray, ref: np.ndarray, max_cells: int = 20_000_000) -> tuple[np.ndarray, np.ndarray]:
    """For each hash in query, find the hash in ref with the smallest Hamming distance; return (distances, indices).
    Works in chunks of about max_cells query x ref pairs, so memory stays around a few hundred MB even
    against the full organizer set (~650k images)."""
    dist = np.full(len(query), 65, dtype=np.int16)
    idx = np.full(len(query), -1, dtype=np.int64)
    if len(ref) == 0:
        return dist, idx
    chunk = max(1, min(4096, max_cells // len(ref)))
    for i in tqdm(range(0, len(query), chunk), desc="Comparing", leave=False, disable=len(query) * len(ref) < 1e9):
        d = popcount(query[i:i + chunk, None] ^ ref[None, :])
        j = d.argmin(1)
        dist[i:i + chunk] = d[np.arange(len(j)), j]
        idx[i:i + chunk] = j
    return dist, idx


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--threshold", type=int, default=4, help="treat images as duplicates if their Hamming distance is <= this value (0 = identical; default 4)")
    ap.add_argument("--scope", choices=("cross", "all"), default="cross", help="cross = check across datasets only; all = also check within each dataset")
    ap.add_argument("--dry-run", action="store_true", help="report only, do not move any files")
    ap.add_argument("--keep-train", nargs="*", default=["organizer"], metavar="NAME",
                    help="datasets whose training images are never removed (default: organizer)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args()

    rows = collect()
    if not rows:
        raise SystemExit("No images found under data/. Run scripts 01 and 02 first.")
    hashes = load_hashes([p for _, _, p in rows], args.workers)
    rows = [r for r in rows if r[2] in hashes]

    train = [r for r in rows if r[1] == "train"]
    evals = [r for r in rows if r[1] != "train"]
    def arr(rs):
        return np.array([hashes[r[2]] for r in rs], dtype=np.uint64)

    # Overlap report: share of the smaller dataset's images that also appear anywhere in the other one
    print(f"\nOverlap between datasets (any split; Hamming distance <= {args.threshold}):")
    for i, da in enumerate(DATASETS):
        for db in DATASETS[i + 1:]:
            a = [r for r in rows if r[0] == da]
            b = [r for r in rows if r[0] == db]
            if len(a) > len(b):
                (da_, a), (db_, b) = (db, b), (da, a)
            else:
                da_, db_ = da, db
            if a and b:
                d, _ = nearest(arr(a), arr(b))
                k = int((d <= args.threshold).sum())
                print(f"  {k:,} of {len(a):,} {da_} images ({k / len(a):.1%}) also appear in {db_}")

    report = []  # (training image to remove, duplicate val/test image, distance)
    kept = 0  # duplicates in protected training sets (reported only)
    for ds in DATASETS:
        q = [r for r in train if r[0] == ds]
        ref = [r for r in evals if args.scope == "all" or r[0] != ds]
        if not q or not ref:
            continue
        dist, idx = nearest(arr(q), arr(ref))
        hits = np.flatnonzero(dist <= args.threshold)
        if ds in args.keep_train:
            kept += len(hits)
            continue
        for k in hits:
            report.append((q[k], ref[idx[k]], int(dist[k])))

    # Cross-dataset duplicates between val/test sets are reported only, not handled
    eval_cross = 0
    for i, da in enumerate(DATASETS):
        for db in DATASETS[i + 1:]:
            a = [r for r in evals if r[0] == da]
            b = [r for r in evals if r[0] == db]
            if a and b:
                d, _ = nearest(arr(a), arr(b))
                eval_cross += int((d <= args.threshold).sum())

    print(f"\nChecked {len(rows)} images (threshold {args.threshold}, scope {args.scope})")
    from collections import Counter
    cnt = Counter((t[0], e[0], e[1]) for t, e, _ in report)
    for (tds, eds, esplit), n in sorted(cnt.items()):
        print(f"  {tds}/train duplicates of {eds}/{esplit}: {n} images")
    if kept:
        print(f"  Not removed (training sets protected by --keep-train {' '.join(args.keep_train)}): {kept} images")
    print(f"  To be removed from training sets: {len(report)} images")
    print(f"  Duplicates between val/test sets of different datasets: {eval_cross} images (reported only, not handled)")

    if not report:
        return
    log = REMOVED / "removed.csv"
    if args.dry_run:
        print("\n[dry-run] No files were moved. Run again without --dry-run to apply.")
        return
    REMOVED.mkdir(parents=True, exist_ok=True)
    new_log = not log.exists()
    with log.open("a", newline="") as f:
        w = csv.writer(f)
        if new_log:
            w.writerow(["removed_train_image", "duplicate_of", "hamming"])
        for (ds, split, img), (_, _, dup), dist in report:
            move_sample(img, REMOVED / ds / split)
            w.writerow([str(img.relative_to(DATA_DIR)), str(dup.relative_to(DATA_DIR)), dist])
    print(f"\nMoved to {REMOVED}; details in {log}")


if __name__ == "__main__":
    main()
