# ===== Helper functions: read the zip, detect the label format, health check, resize/convert =====
import bz2, csv, gc, io, json, os, re, struct, time, xml.etree.ElementTree as ET, zipfile, zlib
from collections import Counter, defaultdict
from pathlib import PurePosixPath

import imagehash
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from tqdm.auto import tqdm

Image.MAX_IMAGE_PIXELS = None  # no warning for very large aerial images
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
SPLIT_ALIASES = {"train": "train", "training": "train", "val": "val", "valid": "val",
                 "validation": "val", "test": "test", "testing": "test"}
SKIP_RE = re.compile(r"(^|/)(__MACOSX|\.)")  # macOS metadata and hidden files


def members(zf):
    return [i for i in zf.infolist() if not i.is_dir() and not SKIP_RE.search(i.filename)]


def ext(name):
    return PurePosixPath(name).suffix.lower()


def split_of(name):
    for part in PurePosixPath(name).parts[:-1]:
        s = SPLIT_ALIASES.get(part.lower())
        if s:
            return s
    return None


def source_of(name, depth=2):
    """Source group: drop directories like train/val/test and images/labels, then join the first `depth` remaining directory names."""
    parts = [p for p in PurePosixPath(name).parts[:-1]
             if p.lower() not in SPLIT_ALIASES and p.lower() not in ("images", "labels", "annotations", "jpegimages")]
    return "/".join(parts[:depth]) or "(root)"


def list_zip(zf):
    ms = members(zf)
    total = sum(m.file_size for m in ms)
    print(f"Files: {len(ms):,}; uncompressed size: {total / 1e9:.1f} GB")
    print("By extension:", dict(Counter(ext(m.filename) for m in ms).most_common(12)))
    tree = Counter()
    for m in ms:
        parts = PurePosixPath(m.filename).parts[:-1]
        for d in range(1, min(len(parts), 3) + 1):
            tree["/".join(parts[:d])] += 1
    print("\nDirectory tree (first 3 levels, file count in parentheses):")
    for k in sorted(tree)[:80]:
        print("  " * (k.count("/")) + f"{k.split('/')[-1]}/  ({tree[k]:,})")
    if len(tree) > 80:
        print(f"  ... {len(tree)} directories in total, showing only the first 80")
    meta = [m.filename for m in ms if ext(m.filename) in (".yaml", ".yml", ".names") or
            PurePosixPath(m.filename).name.lower() in ("classes.txt", "readme.md", "readme.txt")]
    for name in meta[:5]:
        print(f"\n----- {name} -----")
        print(zf.read(name).decode("utf-8", "replace")[:1500])
    return ms


def detect_format(ms):
    c = Counter(ext(m.filename) for m in ms)
    n_img = sum(v for k, v in c.items() if k in IMG_EXTS)
    txt = c[".txt"] - sum(1 for m in ms if PurePosixPath(m.filename).name.lower() in ("classes.txt", "readme.txt"))
    if c[".json"] and not txt and not c[".xml"]:
        return "coco"
    if c[".xml"] >= 0.3 * n_img:
        return "voc"
    if txt >= 0.3 * n_img:
        return "yolo"
    if c[".json"]:
        return "coco"
    raise ValueError(f"Could not recognize the label format: {dict(c)}")


def image_size(zf, name):
    """Read only the file header to get the size, corrected for EXIF orientation (width and height swapped for orientations 5-8). Returns (W, H, has_rotation_tag)."""
    with zf.open(name) as f:
        im = Image.open(f)
        W, H = im.size
        o = im.getexif().get(0x0112, 1)
    return (H, W, True) if o in (5, 6, 7, 8) else (W, H, o not in (1, None))


def yolo_names(zf, ms):
    """Read YOLO class names from data.yaml / classes.txt / *.names; returns None if none is found (class ids are then used as names)."""
    for m in ms:
        n = PurePosixPath(m.filename).name.lower()
        if ext(n) in (".yaml", ".yml"):
            import yaml
            y = yaml.safe_load(zf.read(m.filename))
            if isinstance(y, dict) and "names" in y:
                names = y["names"]
                return {int(k): str(v) for k, v in names.items()} if isinstance(names, dict) else dict(enumerate(map(str, names)))
    for m in ms:
        n = PurePosixPath(m.filename).name.lower()
        if n == "classes.txt" or ext(n) == ".names":
            lines = [l.strip() for l in zf.read(m.filename).decode().splitlines() if l.strip()]
            return dict(enumerate(lines))
    return None


def build_records(zf, ms, fmt, sample=None, seed=0, read_size=True):
    """Normalize to records: {member, split, source, W, H, rotated, boxes: [(class_name, x1, y1, x2, y2), normalized]}.

    For YOLO labels the image size is not in the label file, so it has to be read from each image header.
    Over Google Drive every header read is a separate network round trip, which is slow for hundreds of
    thousands of images. With read_size=False (used for the full conversion) W/H are left as None and the
    conversion workers read the size themselves, in parallel, while they have the image open anyway."""
    imgs = [m.filename for m in ms if ext(m.filename) in IMG_EXTS]
    if sample and sample < len(imgs):
        rng = np.random.default_rng(seed)
        imgs = sorted(rng.choice(imgs, sample, replace=False).tolist())
    by_stem = defaultdict(list)
    for m in ms:
        by_stem[PurePosixPath(m.filename).stem].append(m.filename)
    names_set = {m.filename for m in ms}
    recs, problems = [], Counter()

    def ann_for(img, suffix):
        p = PurePosixPath(img)
        parts = list(p.parts)
        for i in range(len(parts) - 1, -1, -1):  # images/ -> labels/, JPEGImages/ -> Annotations/
            for a, b in (("images", "labels"), ("JPEGImages", "Annotations"), ("images", "annotations")):
                if parts[i] == a:
                    cand = str(PurePosixPath(*parts[:i], b, *parts[i + 1:]).with_suffix(suffix))
                    if cand in names_set:
                        return cand
        cand = str(p.with_suffix(suffix))
        if cand in names_set:
            return cand
        hits = [h for h in by_stem[p.stem] if h.endswith(suffix)]
        return hits[0] if len(hits) == 1 else None

    if fmt == "yolo":
        names = yolo_names(zf, ms) or {}
        for img in tqdm(imgs, desc="Reading YOLO labels"):
            W, H, rot = image_size(zf, img) if read_size else (None, None, None)
            lab = ann_for(img, ".txt")
            boxes = []
            if lab is None:
                problems["no label file"] += 1
            else:
                for line in zf.read(lab).decode().splitlines():
                    p = line.split()
                    if len(p) < 5:
                        continue
                    c, x, y, w, h = int(float(p[0])), *map(float, p[1:5])
                    boxes.append((names.get(c, str(c)), x - w / 2, y - h / 2, x + w / 2, y + h / 2))
            recs.append(dict(member=img, W=W, H=H, rotated=rot, boxes=boxes))
    elif fmt == "voc":
        for img in tqdm(imgs, desc="Reading VOC labels"):
            xml = ann_for(img, ".xml")
            W, H, rot = image_size(zf, img)
            boxes = []
            if xml is None:
                problems["no label file"] += 1
            else:
                for o in ET.fromstring(zf.read(xml)).iter("object"):
                    bb = o.find("bndbox")
                    if bb is None:
                        continue
                    x1, y1, x2, y2 = (float(bb.findtext(k, "0")) for k in ("xmin", "ymin", "xmax", "ymax"))
                    boxes.append(((o.findtext("name") or "").strip(), x1 / W, y1 / H, x2 / W, y2 / H))
            recs.append(dict(member=img, W=W, H=H, rotated=rot, boxes=boxes))
    else:  # coco
        want = set(imgs)
        by_base = defaultdict(list)
        for i in (m.filename for m in ms if ext(m.filename) in IMG_EXTS):
            by_base[PurePosixPath(i).name].append(i)
        seen = set()
        for jm in [m.filename for m in ms if ext(m.filename) == ".json"]:
            j = json.loads(zf.read(jm))
            if not isinstance(j, dict) or "images" not in j or "annotations" not in j:
                continue
            cats = {c["id"]: c["name"] for c in j.get("categories", [])}
            anns = defaultdict(list)
            for a in j["annotations"]:
                anns[a["image_id"]].append(a)
            tokens = re.split(r"[_\-.]", PurePosixPath(jm).stem.lower())  # e.g. instances_train.json -> train
            jsplit = next((SPLIT_ALIASES[t] for t in tokens if t in SPLIT_ALIASES), None) or split_of(jm)
            for im in tqdm(j["images"], desc=f"Reading {jm}"):
                fn = im["file_name"]
                cand = [i for i in by_base.get(PurePosixPath(fn).name, []) if i.endswith(fn)] or by_base.get(PurePosixPath(fn).name, [])
                if len(cand) != 1:
                    problems["COCO image not found in the zip, or ambiguous filename"] += 1
                    continue
                img = cand[0]
                if img not in want:
                    continue
                W, H = im.get("width") or 0, im.get("height") or 0
                Wr, Hr, rot = image_size(zf, img)
                if not W or not H:
                    W, H = Wr, Hr
                boxes = []
                for a in anns[im["id"]]:
                    x, y, w, h = a["bbox"]
                    boxes.append((cats.get(a["category_id"], str(a["category_id"])), x / W, y / H, (x + w) / W, (y + h) / H))
                recs.append(dict(member=img, W=W, H=H, rotated=rot, boxes=boxes, split=jsplit))
                seen.add(img)
        miss = len(want - seen)
        if miss:
            problems["image not in any COCO json (treated as background)"] += miss
            for img in sorted(want - seen):
                W, H, rot = image_size(zf, img)
                recs.append(dict(member=img, W=W, H=H, rotated=rot, boxes=[]))
    for r in recs:
        r["split"] = r.get("split") or split_of(r["member"]) or "all"
        r["source"] = source_of(r["member"])
    for k, v in problems.items():
        if v:
            print(f"[Warning] {k}: {v}")
    return recs


def health_report(recs, sizes=(640, 960, 1280)):
    """Health check: classes, resolution, sources, and box sizes in pixels (after resizing to different input sizes)."""
    img = pd.DataFrame([dict(source=r["source"], split=r["split"], W=r["W"], H=r["H"],
                             n_box=len(r["boxes"]), rotated=r["rotated"]) for r in recs])
    rows = []
    for r in recs:
        side = max(r["W"], r["H"])
        for name, x1, y1, x2, y2 in r["boxes"]:
            mn = min((x2 - x1) * r["W"], (y2 - y1) * r["H"])  # short side of the box (original-image pixels)
            rows.append(dict(source=r["source"], cls=name, short_px=mn, **{f"@{s}": mn * min(1, s / side) for s in sizes}))
    box = pd.DataFrame(rows)
    pd.set_option("display.width", 200, "display.max_columns", 30)
    print(f"Images: {len(img):,}; boxes: {len(box):,}; background images (no boxes): {(img.n_box == 0).sum():,}; "
          f"images with an EXIF rotation tag: {img.rotated.sum():,}.")
    print("\n== Images per split ==\n", img.groupby("split").size().to_string())
    print("\n== Boxes per class (names exactly as in the labels; use them to fill in CLASS_MAP) ==\n", box.cls.value_counts().to_string() if len(box) else "(none)")
    img["long"] = img[["W", "H"]].max(axis=1)
    src = img.groupby("source").agg(images=("long", "size"), boxes=("n_box", "sum"), median_long=("long", "median"))
    print("\n== Resolution (long side, pixels) percentiles ==\n", img.long.describe(percentiles=[.1, .5, .9, .99]).round(0).to_string())
    print(f"\n== Sources (first two directory levels; {len(src)} groups, showing the 30 with the most images) ==\n", src.sort_values("images", ascending=False).head(30).to_string())
    if len(box):
        print("\n== Share of boxes with short side under 8 / 16 px (after resizing to the input size; small images are not upscaled) ==")
        t = {f"@{s}": {"<8px": f"{(box[f'@{s}'] < 8).mean():.1%}", "<16px": f"{(box[f'@{s}'] < 16).mean():.1%}"} for s in sizes}
        print(pd.DataFrame(t).to_string())
        print("\n== Per class: box short side (original-image pixels) percentiles ==\n", box.groupby("cls").short_px.describe(percentiles=[.1, .5, .9]).round(1).to_string())
    return img, box


# ---------------- Resize / convert ----------------
def choose_max_side(r, default, high, small_px):
    """Resize to `default` by default; if that would make the smallest box's short side < small_px, use `high` instead (small aerial targets)."""
    side = max(r["W"], r["H"])
    if side <= default or not r["boxes"]:
        return min(side, default)
    mn = min(min((x2 - x1) * r["W"], (y2 - y1) * r["H"]) for _, x1, y1, x2, y2 in r["boxes"])
    return min(side, high) if mn * default / side < small_px else default


def out_name(member):
    """Path inside the zip -> output filename, keeping the source info to avoid name clashes: a/b/c.jpg -> a__b__c"""
    p = PurePosixPath(member)
    return "__".join([x for x in p.parts[:-1] if x.lower() not in ("images", "jpegimages")] + [p.stem])


_RAW = None  # each worker process: a plain file handle on the zip (no zipfile.ZipFile, see convert_all)


def _init(zip_path):
    global _RAW
    _RAW = open(zip_path, "rb")


def _read_member(loc):
    """Bytes of one zip member, read directly at its offset. loc = (header_offset, compress_size, compress_type)
    from the parent's ZipInfo. Opening zipfile.ZipFile in every worker would load the whole zip directory
    (over a million entries, more than 1 GB) into each process and run out of memory."""
    off, csize, ctype = loc
    _RAW.seek(off)
    h = _RAW.read(30)
    if h[:4] != b"PK\x03\x04":
        raise ValueError(f"no local file header at offset {off}")
    n, e = struct.unpack("<HH", h[26:30])
    _RAW.seek(off + 30 + n + e)
    data = _RAW.read(csize)
    if ctype == zipfile.ZIP_STORED:
        return data
    if ctype == zipfile.ZIP_DEFLATED:
        return zlib.decompress(data, -15)
    if ctype == zipfile.ZIP_BZIP2:
        return bz2.decompress(data)
    raise ValueError(f"unsupported compression type {ctype}")


def _header_size(data):
    """Original (W, H) from the image header, corrected for EXIF orientation."""
    im = Image.open(io.BytesIO(data))
    W, H = im.size
    return (H, W) if im.getexif().get(0x0112, 1) in (5, 6, 7, 8) else (W, H)


def phash_hex(im):
    """64-bit perceptual hash as hex text. Must stay identical to phash_one() in scripts/03_dedup.py,
    because the hashes written here are reused there as a cache."""
    return str(imagehash.phash(im.convert("RGB")))


def _convert(task):
    """Returns (member, out_img, original (W, H), output (w, h), status, pHash of the output image).
    The pHash is computed here because every image is decoded anyway; later deduplication against
    external datasets then does not have to read all organizer images a second time."""
    member, loc, out_img, out_lab, lines, boxes, sizes, quality = task
    data = _read_member(loc)
    if os.path.exists(out_img) and os.path.exists(out_lab):  # resume after interruption
        with Image.open(out_img) as im:
            return member, out_img, _header_size(data), im.size, "skipped", phash_hex(im)
    im = Image.open(io.BytesIO(data))  # lazy: only the header is parsed here
    orient = im.getexif().get(0x0112, 1)
    W, H = (im.height, im.width) if orient in (5, 6, 7, 8) else im.size  # frame the labels refer to
    max_side = choose_max_side(dict(W=W, H=H, boxes=boxes), *sizes)
    os.makedirs(os.path.dirname(out_img), exist_ok=True)
    os.makedirs(os.path.dirname(out_lab), exist_ok=True)
    if im.format == "JPEG" and orient in (1, None) and im.mode in ("RGB", "L") and max(W, H) <= max_side:
        # Already a JPEG of acceptable size: copy the original bytes. Re-encoding would only lose
        # quality (and often make the file bigger) and costs CPU time.
        tmp = out_img + ".tmp"
        with open(tmp, "wb") as f:
            f.write(data)
        with open(out_lab, "w") as f:
            f.write(lines)
        ph = phash_hex(im)  # decodes the full image (only the header was read so far)
        os.replace(tmp, out_img)
        return member, out_img, (W, H), (W, H), "copied", ph
    if im.format == "JPEG" and max(W, H) > max_side:
        # Let the JPEG decoder shrink by 1/2, 1/4 or 1/8 while decoding (both sides stay >= max_side):
        # a 6000x4000 photo then needs about 1/4 or 1/16 of the memory and time. The final resize below is unchanged.
        im.draft(None, (max_side, max_side))
    im = ImageOps.exif_transpose(im).convert("RGB")
    if max(im.size) > max_side:
        s = max_side / max(im.size)
        im = im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.LANCZOS)
    tmp = out_img + ".tmp"
    im.save(tmp, "JPEG", quality=quality)
    with Image.open(tmp) as saved:  # hash the file as written, so it matches a hash computed later from disk
        ph = phash_hex(saved)
    with open(out_lab, "w") as f:
        f.write(lines)
    os.replace(tmp, out_img)  # write the image last, so "image exists" implies "task finished"
    return member, out_img, (W, H), im.size, "done", ph


def _convert_chunk(chunk):
    """Convert a list of tasks; a broken image is reported instead of stopping the whole run."""
    out = []
    for t in chunk:
        try:
            out.append(_convert(t))
        except Exception as ex:  # noqa: BLE001
            out.append(("error", t[0], f"{type(ex).__name__}: {ex}"))
    return out


def mem_available_gb():
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1e6
    except OSError:
        pass
    return 8.0


def safe_workers(want, gb_per_worker=1.2):
    """No more worker processes than the free memory allows (a large image can need about 1 GB while decoding)."""
    return max(1, min(want, int(mem_available_gb() / gb_per_worker)))


def yolo_lines(boxes, class_map, unmapped):
    out = []
    for name, x1, y1, x2, y2 in boxes:
        if name not in class_map:
            unmapped[name] += 1
            continue
        if class_map[name] is None:  # class explicitly ignored
            continue
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(1, x2), min(1, y2)
        if x2 - x1 <= 1e-4 or y2 - y1 <= 1e-4:
            unmapped["(box out of bounds or too small)"] += 1
            continue
        out.append(f"{class_map[name]} {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}\n")
    return "".join(out)


def convert_all(zip_path, recs, out_dir, class_map, default, high, small_px, quality, workers, chunksize=16, zinfo=None):
    """zinfo: {member name: ZipInfo} already read in the notebook (read here if not given)."""
    unmapped = Counter()
    if zinfo is None:
        with zipfile.ZipFile(zip_path) as z:
            zinfo = {m.filename: m for m in z.infolist()}
    tasks, plan = [], {}
    for r in recs:
        n = out_name(r["member"])
        out_img = f"{out_dir}/{r['split']}/images/{n}.jpg"
        out_lab = f"{out_dir}/{r['split']}/labels/{n}.txt"
        if out_img in plan:
            raise ValueError(f"Output filename clash: {r['member']} and {plan[out_img]}")
        plan[out_img] = r["member"]
        zi = zinfo[r["member"]]
        if zi.flag_bits & 0x1:
            raise ValueError(f"Encrypted zip member: {r['member']}")
        tasks.append((r["member"], (zi.header_offset, zi.compress_size, zi.compress_type), out_img, out_lab,
                      yolo_lines(r["boxes"], class_map, unmapped), r["boxes"], (default, high, small_px), quality))
    bad = {k: v for k, v in unmapped.items() if not k.startswith("(")}
    if bad:
        raise ValueError(f"These class names are not in CLASS_MAP (map them, or set them to None to ignore): {bad}")
    if unmapped:
        print("[Warning]", dict(unmapped))
    by_member = {r["member"]: r for r in recs}
    rows, status, errors = [], Counter(), []
    import multiprocessing as mp  # use fork so functions defined in the notebook can be passed to worker processes
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from concurrent.futures.process import BrokenProcessPool

    chunks = [tasks[i:i + chunksize] for i in range(0, len(tasks), chunksize)]
    todo = set(range(len(chunks)))
    n_workers, crashes = safe_workers(workers), 0
    bar = tqdm(total=len(tasks), desc="Converting")
    gc.collect()
    gc.freeze()  # worker processes share the notebook's memory; stop their garbage collector from copying all of it
    try:
        while todo:
            try:
                with ProcessPoolExecutor(n_workers, mp_context=mp.get_context("fork"), initializer=_init, initargs=(zip_path,)) as ex:
                    futs = {ex.submit(_convert_chunk, chunks[i]): i for i in sorted(todo)}
                    for fut in as_completed(futs):
                        for res in fut.result():
                            if res[0] == "error":
                                errors.append(res[1:])
                                status["error"] += 1
                                continue
                            member, out_img, (W, H), (w, h), st, ph = res
                            r = by_member[member]
                            status[st] += 1
                            rows.append(dict(member=member, out=os.path.relpath(out_img, out_dir), split=r["split"], source=r["source"],
                                             orig_w=W, orig_h=H, new_w=w, new_h=h, n_box=len(r["boxes"]), phash=ph))
                        todo.discard(futs[fut])
                        bar.update(len(chunks[futs[fut]]))
            except BrokenProcessPool:
                # A worker was killed, usually for lack of memory. Finished images stay on disk and are skipped
                # on the retry; continue with half as many workers instead of waiting forever.
                crashes += 1
                if crashes > 6:
                    raise RuntimeError("Worker processes keep getting killed (out of memory?). Restart the runtime and run again.")
                n_workers = max(1, min(n_workers // 2, safe_workers(workers)))
                print(f"\n[Warning] a worker process was killed (out of memory?); continuing with {n_workers} workers")
                time.sleep(5)
    finally:
        gc.unfreeze()
        bar.close()
    for root, _, files in os.walk(out_dir):  # half-written files left by killed workers
        for f in files:
            if f.endswith(".tmp"):
                os.remove(os.path.join(root, f))
    if errors:
        print(f"[Warning] {len(errors)} images could not be read and were left out:")
        for m, msg in errors[:10]:
            print("  ", m, "->", msg)
    man = pd.DataFrame(rows).sort_values("out")
    man.to_csv(f"{out_dir}/manifest.csv", index=False)
    print(f"Done: {status['done']:,} images re-encoded, {status['copied']:,} copied unchanged (JPEG, already small enough), "
          f"{status['skipped']:,} already existed and were skipped; workers: {n_workers}; details -> {out_dir}/manifest.csv")
    return man


def dir_size_gb(path):
    return sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(path) for f in fs) / 1e9


def preview(out_dir, split, names, n=12, seed=0, tile=320):
    import random
    from PIL import ImageDraw
    imgs = sorted(os.listdir(f"{out_dir}/{split}/images"))
    random.Random(seed).shuffle(imgs)
    colors = [(255, 40, 40), (40, 120, 255), (40, 200, 40), (255, 200, 0)]
    picked = []
    for f in imgs:
        lab = f"{out_dir}/{split}/labels/{PurePosixPath(f).stem}.txt"
        lines = [l.split() for l in open(lab).read().splitlines() if l.strip()]
        if lines:
            picked.append((f, lines))
        if len(picked) == n:
            break
    cols = 4
    sheet = Image.new("RGB", (cols * tile, ((len(picked) + cols - 1) // cols) * tile), "white")
    for k, (f, lines) in enumerate(picked):
        im = Image.open(f"{out_dir}/{split}/images/{f}").convert("RGB")
        im.thumbnail((tile, tile))
        d = ImageDraw.Draw(im)
        W, H = im.size
        for c, x, y, w, h in lines:
            c, x, y, w, h = int(c), *map(float, (x, y, w, h))
            col = colors[c % len(colors)]
            d.rectangle(((x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H), outline=col, width=2)
            d.text(((x - w / 2) * W + 2, (y - h / 2) * H), names.get(c, str(c)), fill=col)
        sheet.paste(im, ((k % cols) * tile, (k // cols) * tile))
    return sheet
