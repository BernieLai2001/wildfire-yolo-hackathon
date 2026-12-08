"""Import the organizer data: place the dataset produced by the Colab notebook into data/organizer/.

Input is the output of notebooks/01_colab_organizer_to_kaggle.ipynb (on Kaggle: /kaggle/input/<dataset-name>/):
    {train,val,test}/images/*.jpg  +  labels/*.txt (0=fire, 1=smoke, 2=ground vehicle, optionally more classes)
    processing.json  manifest.csv

The organizer data has two extra classes (3=aerial vehicle, 4=sea vehicle) that the competition does not
score. The notebook keeps them; this script drops their boxes by default, so those objects become
background. Classes are matched by name against configs/classes.txt, which must be a prefix of the
classes used in processing.json.

Images are not copied: data/organizer/ gets links pointing at the originals (fine even though the Kaggle input dir is read-only).
Label files are small, so they are copied; later scripts can then write files next to them.
If manifest.csv has a phash column (computed by the notebook), those hashes are added to the pHash cache
used by 03_dedup.py, so deduplication does not have to read all organizer images again.

Usage (Kaggle):
    python scripts/00_link_organizer.py --src /kaggle/input/wildfire-organizer-small-part{1,2,3,4}

The notebook uploads the data in several parts (each its own Kaggle dataset); pass all of them to --src
and they are merged into one dataset. Image names are unique across parts.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

from common import CLASS_NAMES, DATA_DIR, IMG_EXTS, PHASH_CACHE, PROJECT_ROOT, SPLITS, ensure_empty_output, link_or_copy, read_yolo


def resolve_src(src: Path) -> Path:
    """Find the split directories of one part and check its class ids."""
    src = src if src.is_absolute() else PROJECT_ROOT / src
    if not src.is_dir():
        raise SystemExit(f"Directory not found: {src}")
    # Uploading to Kaggle with --dir-mode zip may add an extra nested directory of the same name; descend automatically
    while not any((src / s).is_dir() for s in (*SPLITS, "all")):
        subs = [d for d in src.iterdir() if d.is_dir()]
        if len(subs) != 1:
            raise SystemExit(f"No train/val/test directories under {src}")
        src = subs[0]

    proc = src / "processing.json"
    if proc.exists():
        names = {int(k): v for k, v in json.loads(proc.read_text())["target_names"].items()}
        if any(names.get(k) != v for k, v in CLASS_NAMES.items()):
            raise SystemExit(f"Class mismatch: data processing used {names}, but configs/classes.txt has {CLASS_NAMES}")
        extra = {k: v for k, v in names.items() if k not in CLASS_NAMES}
        if extra:
            print(f"[info] Boxes of classes not in configs/classes.txt are dropped: {extra}")
    else:
        print("[warning] No processing.json, so class ids cannot be verified. Make sure the labels already use the ids in configs/classes.txt.")

    if (src / "all").is_dir() and not any((src / s).is_dir() for s in SPLITS):
        raise SystemExit("The data has not been split into train/val/test yet (everything is in all/).\n"
                         "The split must be grouped by source (see the source column of manifest.csv) and will be decided after reviewing the data health check, so no automatic split is done for now.")

    return src


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, type=Path, nargs="+", help="notebook output directories, one per part (on Kaggle: /kaggle/input/...)")
    ap.add_argument("--name", default="organizer", help="dataset name under data/ (default: organizer)")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    srcs = [resolve_src(p) for p in args.src]
    ensure_empty_output(args.name, args.overwrite)
    known, manifest_rows = {}, []  # "<split>/images/<file>" -> pHash from the notebook
    for src in srcs:
        if (src / "manifest.csv").exists():
            with (src / "manifest.csv").open(newline="") as f:
                rows = list(csv.DictReader(f))
            manifest_rows += rows
            known.update({r["out"]: r["phash"] for r in rows if r.get("phash")})
    cache_rows = []
    bad = dropped = 0
    for split in SPLITS:
        n = 0
        for src, img in [(src, img) for src in srcs if (src / split / "images").is_dir() for img in sorted((src / split / "images").iterdir())]:
            if img.suffix.lower() not in IMG_EXTS:
                continue
            lab = src / split / "labels" / f"{img.stem}.txt"
            dst_lab = DATA_DIR / args.name / split / "labels" / f"{img.stem}.txt"
            dst_lab.parent.mkdir(parents=True, exist_ok=True)
            if lab.exists():
                lines = [l for l in lab.read_text().splitlines() if l.split()]
                keep = [l for l in lines if int(float(l.split()[0])) in CLASS_NAMES]
                dropped += len(lines) - len(keep)
                dst_lab.write_text("".join(l + "\n" for l in keep))
                bad += sum(1 for b in read_yolo(dst_lab) if b[0] not in CLASS_NAMES)
            else:
                dst_lab.write_text("")
            dst_img = DATA_DIR / args.name / split / "images" / img.name
            if dst_img.exists() or dst_img.is_symlink():
                raise SystemExit(f"{img.name} appears in more than one part")
            link_or_copy(img, dst_img)
            h = known.get(f"{split}/images/{img.name}")
            if h:
                st = dst_img.stat()  # follows a symlink, as 03_dedup.py does when it checks the cache
                cache_rows.append([str(dst_img.relative_to(DATA_DIR)), st.st_size, st.st_mtime, h])
            n += 1
        if n:
            print(f"  {split:5s}: {n} images")
    if dropped:
        print(f"  dropped {dropped} boxes of classes outside configs/classes.txt")
    if bad:
        raise SystemExit(f"{bad} boxes have class ids not listed in configs/classes.txt; please check.")
    if cache_rows:
        prefix = f"{args.name}/"
        old = []
        if PHASH_CACHE.exists():
            with PHASH_CACHE.open(newline="") as f:
                old = [r for r in csv.reader(f) if not r[0].startswith(prefix)]
        PHASH_CACHE.parent.mkdir(parents=True, exist_ok=True)
        with PHASH_CACHE.open("w", newline="") as f:
            csv.writer(f).writerows(old + cache_rows)
        print(f"  reused {len(cache_rows)} pHashes from manifest.csv -> {PHASH_CACHE.relative_to(PROJECT_ROOT)}")
    if manifest_rows:
        with (DATA_DIR / args.name / "manifest.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(manifest_rows[0]))
            w.writeheader()
            w.writerows(manifest_rows)
    for i, src in enumerate(srcs, 1):
        if (src / "processing.json").exists():
            shutil.copyfile(src / "processing.json", DATA_DIR / args.name / (f"processing_part{i}.json" if len(srcs) > 1 else "processing.json"))
    print(f"Done -> data/{args.name}/")


if __name__ == "__main__":
    main()
