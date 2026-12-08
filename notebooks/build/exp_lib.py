# ===== Shared experiment helpers (the same code is in notebooks 02, 03 and 04; just run this cell) =====
import bz2, gc, hashlib, io, json, math, os, random, re, shutil, struct, tarfile, time, zipfile, zlib
from collections import Counter
from multiprocessing import get_context
from pathlib import PurePosixPath

import pandas as pd
import torch
import yaml
from PIL import Image, ImageOps
from tqdm.auto import tqdm
from ultralytics import YOLO

Image.MAX_IMAGE_PIXELS = None
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
SPLIT_ALIASES = {"train": "train", "val": "val", "valid": "val", "validation": "val"}
SCORED = [0, 1, 2]  # organizer ids that are scored: fire, smoke, ground vehicles
DEVICE = 0 if torch.cuda.is_available() else "cpu"
WORKERS = max(8, 4 * (os.cpu_count() or 2))  # reading from Drive is mostly network wait, so more processes than cores
VAL_DIR = "/content/_val" if os.path.isdir("/content") else "/tmp/_val"
pd.set_option("display.width", 220, "display.max_columns", 40)


# ---------------- Settings shared by all small experiments ----------------
def base_config_path(runs):
    return f"{runs}/base_config.json"


def save_base_config(runs, cfg):
    """Notebook 02 writes the settings every small experiment must share (sample, epochs, model...)."""
    path = base_config_path(runs)
    if os.path.exists(path):
        old = json.load(open(path))
        if old != cfg:
            raise ValueError(f"{path} already holds different settings:\n  saved: {old}\n  now:   {cfg}\n"
                             "Results trained with different settings are not comparable. Restore the saved values, "
                             "or delete the file on purpose to start a new series of experiments.")
        return
    json.dump(cfg, open(path, "w"), indent=2)


def load_base_config(runs, fallback):
    """Notebooks 03 and 04 reuse exactly the settings of notebook 02, so all groups are comparable."""
    path = base_config_path(runs)
    if os.path.exists(path):
        cfg = json.load(open(path))
        print("Using the shared settings from", path, "->", cfg)
        return cfg
    print(f"[warning] {path} not found (run notebook 02 first). Using the defaults in this notebook: {fallback}")
    return dict(fallback)


# ---------------- Organizer data: sampling and extraction ----------------
def _split_of(name):
    for part in PurePosixPath(name).parts[:-1]:
        if part.lower() in SPLIT_ALIASES:
            return SPLIT_ALIASES[part.lower()]
    return None


def _label_of(img):
    parts = list(PurePosixPath(img).parts)
    i = len(parts) - 1 - parts[::-1].index("images")
    return str(PurePosixPath(*parts[:i], "labels", *parts[i + 1:]).with_suffix(".txt"))


def open_organizer(zip_path):
    """Returns (set of member names, class names {id: name}, {"train": [...], "val": [...]} image members)."""
    zf = zipfile.ZipFile(zip_path)
    names = [n for n in zf.namelist() if not n.endswith("/") and not re.search(r"(^|/)(__MACOSX|\.)", n)]
    yml = [n for n in names if n.endswith((".yaml", ".yml"))]
    cls_names = yaml.safe_load(zf.read(yml[0]))["names"] if yml else None
    cls_names = dict(enumerate(cls_names)) if isinstance(cls_names, list) else cls_names
    print("Organizer data.yaml classes:", cls_names)
    assert cls_names and [cls_names[i] for i in SCORED] == ["fire", "smoke", "ground vehicles"], \
        "Class ids differ from what these notebooks assume"
    imgs = {"train": [], "val": []}
    for n in names:
        if PurePosixPath(n).suffix.lower() in IMG_EXTS and "images" in PurePosixPath(n).parts and _split_of(n) in imgs:
            imgs[_split_of(n)].append(n)
    return set(names), cls_names, imgs


def sample_organizer(runs, imgs, train_frac, val_n, seed):
    """Random subset with a fixed seed. Saved to Drive so every notebook trains and validates on the very same images."""
    path = f"{runs}/organizer_sample_frac{train_frac}_val{val_n}_seed{seed}.json"
    if os.path.exists(path):
        pick = json.load(open(path))
    else:
        rng = random.Random(seed)
        pick = {"train": sorted(rng.sample(sorted(imgs["train"]), int(len(imgs["train"]) * train_frac))),
                "val": sorted(rng.sample(sorted(imgs["val"]), min(val_n, len(imgs["val"]))))}
        json.dump(pick, open(path, "w"))
    print("Organizer subset:", {k: f"{len(v):,} of {len(imgs[k]):,}" for k, v in pick.items()}, "->", path)
    return pick


_ZFS = {}


def _zf(path):
    if path not in _ZFS:
        _ZFS[path] = zipfile.ZipFile(path)
    return _ZFS[path]


# Worker processes must not open the big organizer zip with zipfile: its 1.3 million entries cost ~3 GB per
# process and the runtime runs out of memory (workers get killed and the pool hangs or crawls). Instead the
# parent looks up where each needed member sits (_LOC) and the workers read the bytes directly from the file.
_LOC, _RAW = {}, {}


def _raw_read(path, member):
    off, csize, ctype = _LOC[(path, member)]
    f = _RAW.get(path)
    if f is None:
        f = _RAW[path] = open(path, "rb")
    f.seek(off)
    h = f.read(30)
    assert h[:4] == b"PK\x03\x04", f"Bad local header for {member}"
    n, e = struct.unpack("<HH", h[26:30])
    f.seek(off + 30 + n + e)
    data = f.read(csize)
    if ctype == zipfile.ZIP_STORED:
        return data
    if ctype == zipfile.ZIP_DEFLATED:
        return zlib.decompress(data, -15)
    if ctype == zipfile.ZIP_BZIP2:
        return bz2.decompress(data)
    raise ValueError(f"Unsupported compression {ctype} for {member}")


def _save_image(task):
    """Write one image from a zip to disk: copy the JPEG bytes if it needs no change, otherwise rotate upright,
    downsize to max_side and re-encode. Also reads its label file (inside the worker, so Drive reads run in parallel)
    and, if asked, computes the perceptual hash of the written image."""
    zip_path, member, label_member, out, max_side, want_hash = task
    lines = _raw_read(zip_path, label_member).decode().splitlines() if label_member else []
    if not os.path.exists(out):
        data = _raw_read(zip_path, member)
        im = Image.open(io.BytesIO(data))
        if im.format == "JPEG" and im.getexif().get(0x0112, 1) in (1, None) and im.mode in ("RGB", "L") and max(im.size) <= max_side:
            open(out + ".tmp", "wb").write(data)
        else:
            im = ImageOps.exif_transpose(im).convert("RGB")
            if max(im.size) > max_side:
                s = max_side / max(im.size)
                im = im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.LANCZOS)
            im.save(out + ".tmp", "JPEG", quality=90)
        os.replace(out + ".tmp", out)
    h = None
    if want_hash:
        import imagehash
        with Image.open(out) as im:
            h = str(imagehash.phash(im.convert("RGB")))
    return member, out, lines, h


def extract(tasks, desc="Extracting"):
    """Run _save_image over tasks in parallel; returns {member: (out_path, label lines, hash)}."""
    _LOC.clear()
    for t in tasks:
        os.makedirs(os.path.dirname(t[3]), exist_ok=True)
        zf = _zf(t[0])
        for m in (t[1], t[2]):
            if m:
                i = zf.getinfo(m)
                _LOC[(t[0], m)] = (i.header_offset, i.compress_size, i.compress_type)
    # Read in file order: on Drive, nearby reads are served from read-ahead, random ones each wait for the network.
    tasks = sorted(tasks, key=lambda t: (t[0], _LOC[(t[0], t[1])][0]))
    res = {}
    gc.collect()
    gc.freeze()   # keep the parent's big objects out of the workers' garbage collector (no copy-on-write growth)
    try:
        with get_context("fork").Pool(WORKERS) as pool:
            for member, out, lines, h in tqdm(pool.imap_unordered(_save_image, tasks, chunksize=16), total=len(tasks), desc=desc):
                res[member] = (out, lines, h)
    finally:
        gc.unfreeze()
    return res


def _subset_cache_path(cache_dir, pick, max_side):
    key = hashlib.md5(json.dumps([pick, max_side], sort_keys=True).encode()).hexdigest()[:10]
    return f"{cache_dir}/organizer_subset_{sum(len(v) for v in pick.values())}_{key}.tar"


def _restore_subset(tar_path, work, pick):
    t0 = time.time()
    with tarfile.open(tar_path) as tf:
        tf.extractall(work, filter="data") if hasattr(tarfile, "data_filter") else tf.extractall(work)
    labels = json.load(open(f"{work}/subset_labels.json"))
    print(f"Organizer subset restored from {tar_path} in {time.time() - t0:.0f} s (no zip reads)")
    return {s: [(f"{work}/images/{s}/{PurePosixPath(m).stem}.jpg", labels[m]) for m in pick[s]] for s in pick}


def _save_subset(tar_path, work, org, pick, margin_gb=1.5):
    """Write the extracted subset as one tar on Drive, if it fits with margin_gb to spare."""
    labels = {m: lines for s in pick for m, (_, lines) in zip(pick[s], org[s])}
    json.dump(labels, open(f"{work}/subset_labels.json", "w"))
    size = sum(os.path.getsize(p) for s in org for p, _ in org[s])
    free = shutil.disk_usage(os.path.dirname(tar_path)).free
    if free < size + margin_gb * 1e9:
        print(f"Not caching the subset on Drive: needs {size / 1e9:.1f} GB + {margin_gb} GB spare, {free / 1e9:.1f} GB free")
        return
    t0 = time.time()
    with tarfile.open(tar_path + ".part", "w") as tf:
        tf.add(f"{work}/subset_labels.json", "subset_labels.json")
        for s in org:
            for p, _ in org[s]:
                tf.add(p, f"images/{s}/{os.path.basename(p)}")
    os.replace(tar_path + ".part", tar_path)
    print(f"Subset cached to {tar_path} ({size / 1e9:.1f} GB, {time.time() - t0:.0f} s): later notebooks skip the zip")


def prepare_organizer(zip_path, name_set, pick, work, max_side, cache_dir=None):
    """Extract the sampled organizer images once to work/images/<split>/. Returns {split: [(image path, 5-class label lines)]}.
    cache_dir (on Drive): the extracted subset is saved there as one tar and restored from it next time (a few
    minutes instead of hours of random reads from the zip). Delete the tar to force a fresh extraction."""
    tar_path = _subset_cache_path(cache_dir, pick, max_side) if cache_dir else None
    if tar_path and os.path.exists(tar_path):
        return _restore_subset(tar_path, work, pick)
    tasks = []
    for s in pick:
        for m in pick[s]:
            lab = _label_of(m)
            tasks.append((zip_path, m, lab if lab in name_set else None, f"{work}/images/{s}/{PurePosixPath(m).stem}.jpg", max_side, False))
    stems = Counter(t[3] for t in tasks)
    assert max(stems.values()) == 1, "Duplicate file names in the subset"
    res = extract(tasks, "Extracting organizer subset")
    org = {s: [(res[m][0], [l for l in res[m][1] if l.split()]) for m in pick[s]] for s in pick}
    if tar_path:
        os.makedirs(cache_dir, exist_ok=True)
        _save_subset(tar_path, work, org, pick)
    return org


def keep_classes(lines, keep):
    return [l for l in lines if int(float(l.split()[0])) in keep]


def make_dataset(root, items, names):
    """items: {split: [(source image, label lines)]}. Images are hard-linked (no extra disk space); writes root/data.yaml."""
    shutil.rmtree(root, ignore_errors=True)  # labels may differ from an earlier build
    count = Counter()
    for split, rows in items.items():
        os.makedirs(f"{root}/{split}/images")
        os.makedirs(f"{root}/{split}/labels")
        for src, lines in rows:
            stem = PurePosixPath(src).stem
            os.link(src, f"{root}/{split}/images/{stem}.jpg")
            with open(f"{root}/{split}/labels/{stem}.txt", "w") as f:
                f.write("".join(l + "\n" for l in lines))
            count[(split, "images")] += 1
            for l in lines:
                count[(split, names[int(float(l.split()[0]))])] += 1
    with open(f"{root}/data.yaml", "w") as f:
        yaml.safe_dump({"path": root, "train": "train/images", "val": "val/images", "names": dict(names)}, f, sort_keys=False)
    print(os.path.basename(root), {f"{s}/{k}": v for (s, k), v in sorted(count.items())})
    return f"{root}/data.yaml"


def organizer_items(org, n_classes):
    """Organizer subset with labels for option A (3 classes) or B (5 classes)."""
    keep = set(range(n_classes))
    return {s: [(p, keep_classes(l, keep)) for p, l in rows] for s, rows in org.items()}


# ---------------- Training and evaluation ----------------
def train_run(run_dir, data, model, epochs, **kw):
    """Train into run_dir (on Drive). A finished run is skipped; an interrupted one resumes from last.pt."""
    last, best, csv_path = f"{run_dir}/weights/last.pt", f"{run_dir}/weights/best.pt", f"{run_dir}/results.csv"
    done = sum(1 for _ in open(csv_path)) - 1 if os.path.exists(csv_path) else 0
    name = os.path.basename(run_dir)
    if done >= epochs and os.path.exists(best):
        print(f"{name}: already finished ({done} epochs), skipping")
        return best
    if os.path.exists(last):
        try:
            print(f"{name}: resuming from {last} ({done} epochs done)")
            YOLO(last).train(resume=True)
        except Exception as e:  # e.g. the run had in fact already finished
            print(f"{name}: could not resume ({e}); it may already be complete")
        return best
    print(f"{name}: training {epochs} epochs from {model}")
    YOLO(model).train(data=data, epochs=epochs, project=os.path.dirname(run_dir), name=name, exist_ok=True,
                      plots=False, deterministic=True, workers=min(8, os.cpu_count() or 2), device=DEVICE, **kw)
    return best


def evaluate(weights, data, names, imgsz, batch=32, device=None, **kw):
    """Validate and keep only the three scored classes. Returns per-class AP50-95, AP50, precision, recall and their means.
    The per-class AP of a scored class does not depend on predictions of other classes, so 3- and 5-class models are comparable."""
    m = YOLO(weights, task="detect").val(data=data, imgsz=imgsz, batch=batch, plots=False, verbose=False, device=DEVICE if device is None else device,
                          project=VAL_DIR, name="v", exist_ok=True, **kw)
    idx = list(m.box.ap_class_index)
    row = {}
    for c in SCORED:
        i = idx.index(c) if c in idx else None
        nan = float("nan")
        row[f"AP50-95 {names[c]}"] = float(m.box.all_ap[i].mean()) if i is not None else nan
        row[f"AP50 {names[c]}"] = float(m.box.all_ap[i][0]) if i is not None else nan
        row[f"P {names[c]}"] = float(m.box.p[i]) if i is not None else nan
        row[f"R {names[c]}"] = float(m.box.r[i]) if i is not None else nan
    for k in ("AP50-95", "AP50", "P", "R"):
        row[f"{k} (3 scored)"] = sum(row[f"{k} {names[c]}"] for c in SCORED) / len(SCORED)
    return row


def show(res, cols=None):
    """Print a results table in points (x100)."""
    t = res if cols is None else res[cols]
    print((t * 100).round(2).to_string())


def append_log(runs, res, experiment, **params):
    """Append results to experiment_log.csv on Drive (a required submission item). Columns may differ between experiments."""
    path = f"{runs}/experiment_log.csv"
    df = res.reset_index().assign(experiment=experiment, logged=pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"), **params)
    if os.path.exists(path):
        df = pd.concat([pd.read_csv(path), df], ignore_index=True)
    df.to_csv(path, index=False)
    print(f"Appended {len(res)} rows to {path}")


# ---------------- Deciding: is a difference real or noise? ----------------
def save_noise(runs, a, b, a_name, b_name):
    pts = abs(a - b) * 100
    json.dump({"noise_points": pts, "runs": [a_name, b_name]}, open(f"{runs}/noise.json", "w"))
    return pts


def load_noise(runs):
    path = f"{runs}/noise.json"
    if os.path.exists(path):
        return json.load(open(path))["noise_points"]
    print("[warning] noise.json not found (train A_s1 in notebook 02); assuming the seed noise is 0.5 points")
    return 0.5


def thresholds(noise):
    """A single repeat gives only a rough noise estimate, so the bar is set at about twice the measured difference,
    and never below the rule agreed before (1 point = real, 0.5 point = noise)."""
    return max(1.0, 2 * noise), max(0.5, noise)


def judge(diff_points, noise):
    real, same = thresholds(noise)
    if abs(diff_points) > real:
        return "real difference"
    if abs(diff_points) < same:
        return "no real difference"
    return "unclear (consider another seed or more data)"


def pick_winner(res, col, simplicity, noise):
    """Best score wins, unless a simpler option is within the noise of it: then the simpler one is preferred."""
    real, _ = thresholds(noise)
    best = res[col].idxmax()
    close = [o for o in simplicity if o in res.index and (res.loc[best, col] - res.loc[o, col]) * 100 <= real]
    choice = close[0] if close else best
    print(f"\nNoise from the seed repeat: {noise:.2f} points -> a difference counts as real above {real:.2f} points.")
    print(f"Highest score: {best} ({res.loc[best, col] * 100:.2f}).", end=" ")
    if choice != best:
        print(f"{choice} is within {real:.2f} points and simpler, so it is recommended.")
    else:
        print(f"Recommended: {best}.")
    return choice
