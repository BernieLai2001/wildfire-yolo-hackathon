# ===== External datasets: download, read, check overlap with the organizer data, pseudo-label vehicles =====
# (same code in notebooks 03 and 04; uses the zip-reading helpers from notebook 01 defined above)
import glob, urllib.request
import numpy as np

OUR_IDS = {"fire": 0, "smoke": 1}
# Our class id -> COCO class ids used for pseudo-labels:
# 2 ground vehicle = car, motorcycle, bus, truck; 3 aerial vehicle = airplane; 4 sea vehicle = boat
COCO_GROUPS = {2: [2, 3, 5, 7], 3: [4], 4: [8]}
GROUPS = {"A_drop": (3, "drop"), "A_pseudo": (3, "pseudo"), "B_drop": (5, "drop"), "B_pseudo": (5, "pseudo")}


def fetch_external(name, source, dest_root):
    """source: 'kaggle:<owner>/<dataset>', an http(s) link to a zip, or the path of a zip (e.g. on Drive). Returns the local zip path."""
    d = f"{dest_root}/{name}"
    os.makedirs(d, exist_ok=True)
    if source.startswith("kaggle:"):
        zips = glob.glob(f"{d}/*.zip")
        if not zips:
            assert os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"), \
                "Add KAGGLE_USERNAME and KAGGLE_KEY in Colab Secrets (key icon in the left sidebar)"
            r = subprocess.run(["kaggle", "datasets", "download", "-d", source[7:], "-p", d], capture_output=True, text=True)
            print(r.stdout[-500:], r.stderr[-1000:])
            zips = glob.glob(f"{d}/*.zip")
        assert len(zips) == 1, f"Expected one zip in {d}, found {zips}"
        return zips[0]
    if source.startswith(("http://", "https://")):
        path = f"{d}/{name}.zip"
        if not os.path.exists(path):
            urllib.request.urlretrieve(source, path + ".part")
            os.replace(path + ".part", path)
        return path
    assert os.path.exists(source), f"{name}: file not found: {source}"
    return source


def auto_class_map(label_names):
    """Map dataset label names to fire/smoke by name. Anything else must be mapped by hand in EXTERNAL[...]['class_map']."""
    out, unknown = {}, []
    for n in label_names:
        l = str(n).lower()
        if "smoke" in l:
            out[n] = "smoke"
        elif "fire" in l or "flame" in l:
            out[n] = "fire"
        else:
            unknown.append(n)
    if unknown:
        raise ValueError(f"Cannot map these label names automatically: {unknown}. Set class_map for this dataset, "
                         "e.g. {'0': 'smoke', '1': 'fire'}; use None to drop a class.")
    return out


def read_external(name, zip_path, class_map=None):
    """Returns ([(member, YOLO label lines with our ids)], label-name -> our name map)."""
    zf = zipfile.ZipFile(zip_path)
    ms = members(zf)
    fmt = detect_format(ms)
    recs = build_records(zf, ms, fmt, read_size=False)
    counts = Counter(b[0] for r in recs for b in r["boxes"])
    print(f"{name}: format {fmt}, {len(recs):,} images, boxes per label name: {dict(counts)}")
    cmap = class_map or auto_class_map(counts)
    ids = {n: (OUR_IDS[v] if v else None) for n, v in cmap.items()}
    unmapped = Counter()
    rows = [(r["member"], yolo_lines(r["boxes"], ids, unmapped).splitlines()) for r in recs]
    bad = {k: v for k, v in unmapped.items() if not k.startswith("(")}
    assert not bad, f"{name}: label names missing from class_map: {bad}"
    print(f"{name}: class map {cmap}; empty images (background): {sum(1 for _, l in rows if not l):,}")
    return rows, cmap, fmt


def ext_image_path(work, name, member):
    return f"{work}/ext/{name}/x_{name}__{out_name(member)}.jpg"


def warmth_check(items, n=300, margin=5, strict=True):
    """Fire is red/yellow, smoke grey/white: mean(R - B) inside fire boxes should exceed smoke boxes. Catches swapped class ids.
    strict=False (labels stored by name, e.g. VOC/COCO, so ids cannot be swapped): only warn. Aerial smoke boxes are large
    and often contain the burning area and brown ground, so the two means can be close without anything being wrong."""
    w = {0: [], 1: []}
    for p, lines in [x for x in items if x[1]][:n]:
        im = np.asarray(Image.open(p).convert("RGB").resize((256, 256)), dtype=np.float32)
        for l in lines:
            c, x, y, bw, bh = int(l.split()[0]), *map(float, l.split()[1:5])
            x1, y1, x2, y2 = (int(max(0, v) * 256) for v in (x - bw / 2, y - bh / 2, x + bw / 2, y + bh / 2))
            crop = im[y1:max(y2, y1 + 1), x1:max(x2, x1 + 1)]
            if c in w and crop.size:
                w[c].append(float((crop[..., 0] - crop[..., 2]).mean()))
    if not w[0] or not w[1]:
        print("  warmth check skipped (needs both fire and smoke boxes)")
        return
    f, s = np.mean(w[0]), np.mean(w[1])
    print(f"  warmth check: mean(R-B) fire {f:.1f}, smoke {s:.1f}")
    if f - s > margin:
        return
    msg = "Fire boxes are not clearly warmer than smoke boxes"
    assert not strict, msg + ": the class ids are probably swapped. Fix class_map."
    print(f"  Note: {msg}. Labels here are stored by name, so they cannot be swapped; continuing.")


# ---------------- Perceptual-hash comparison ----------------
if hasattr(np, "bitwise_count"):
    def popcount(a):
        return np.bitwise_count(a)
else:
    _TABLE = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)

    def popcount(a):
        return _TABLE[a.view(np.uint8).reshape(*a.shape, 8)].sum(-1)


def nearest_dist(query, ref, max_cells=20_000_000):
    """Smallest Hamming distance from each query hash to any ref hash (chunked to keep memory low)."""
    dist = np.full(len(query), 65, dtype=np.int16)
    if len(ref) == 0:
        return dist
    chunk = max(1, min(4096, max_cells // len(ref)))
    for i in tqdm(range(0, len(query), chunk), desc="Comparing hashes", leave=False):
        dist[i:i + chunk] = popcount(query[i:i + chunk, None] ^ ref[None, :]).min(1)
    return dist


def hex_to_u64(hashes):
    return np.array([int(h, 16) for h in hashes], dtype=np.uint64)


def _hash_member(task):
    zip_path, member = task
    import imagehash
    try:
        with Image.open(io.BytesIO(_zf(zip_path).read(member))) as im:
            return member, str(imagehash.phash(ImageOps.exif_transpose(im).convert("RGB")))
    except Exception:
        return member, ""


def organizer_hashes(manifest_path, cache_path, zip_path, imgs):
    """pHash of every organizer image. Taken from notebook 01's manifest.csv if available (no image reading),
    else from a cache on Drive, else computed from the zip (1-3 hours on a CPU runtime, then cached)."""
    if manifest_path and os.path.exists(manifest_path):
        df = pd.read_csv(manifest_path, usecols=["member", "phash"]).dropna()
        n_all = sum(len(v) for v in imgs.values())
        print(f"Organizer hashes from {manifest_path}: {len(df):,} of {n_all:,} images")
        if len(df) < 0.99 * n_all:
            print("[warning] notebook 01 has not finished all parts yet, so the overlap is underestimated. "
                  "Wait for it, or delete pool.csv and re-run Part 1 once it is done.")
        return df
    if os.path.exists(cache_path):
        df = pd.read_csv(cache_path).dropna()
        print(f"Organizer hashes from {cache_path}: {len(df):,}")
        return df
    print("No manifest with hashes yet: hashing all organizer images from the zip (slow; the result is cached on Drive)")
    tasks = [(zip_path, m) for s in imgs for m in imgs[s]]
    out = []
    with get_context("fork").Pool(WORKERS) as pool:
        for m, h in tqdm(pool.imap_unordered(_hash_member, tasks, chunksize=64), total=len(tasks), desc="Hashing organizer images"):
            out.append((m, h))
    df = pd.DataFrame(out, columns=["member", "phash"])
    df = df[df.phash != ""]
    df.to_csv(cache_path, index=False)
    return df


# ---------------- Pool of external images (saved on Drive) ----------------
def pool_path(runs):
    return f"{runs}/external/pool.csv"


def build_pool(runs, work, external, org_hash, max_side, threshold=4):
    """Download and read every external dataset, hash its images, flag those that already appear in the organizer data.
    Writes RUNS/external/pool.csv: dataset, member, label lines, pHash, distance to the nearest organizer image."""
    ref = hex_to_u64(org_hash.phash)
    frames, done = [], set()
    if os.path.exists(pool_path(runs)):   # keep datasets already processed; only new ones are downloaded and hashed
        old = pd.read_csv(pool_path(runs))
        old = old[old.dataset.isin([n for n, c in external.items() if c.get("source")])]
        done = set(old.dataset)
        if done:
            frames.append(old)
            print(f"Reusing {pool_path(runs)} for: {', '.join(sorted(done))}")
    for name, cfg in external.items():
        if not cfg.get("source"):
            print(f"{name}: no source set, skipped")
            continue
        if name in done:
            continue
        if not cfg["source"].startswith(("kaggle:", "http://", "https://")) and not os.path.exists(cfg["source"]):
            print(f"{name}: {cfg['source']} not found, skipped")
            continue
        zp = fetch_external(name, cfg["source"], f"{work}/zips")
        rows, cmap, fmt = read_external(name, zp, cfg.get("class_map"))
        tasks = [(zp, m, None, ext_image_path(work, name, m), max_side, True) for m, _ in rows]
        res = extract(tasks, f"Extracting + hashing {name}")
        warmth_check([(res[m][0], l) for m, l in rows], strict=(fmt == "yolo"))
        df = pd.DataFrame({"dataset": name, "member": [m for m, _ in rows], "labels": [json.dumps(l) for _, l in rows],
                           "phash": [res[m][2] for m, _ in rows]})
        df["dist"] = nearest_dist(hex_to_u64(df.phash), ref)
        frames.append(df)
        os.makedirs(f"{runs}/external", exist_ok=True)
        pd.concat(frames, ignore_index=True).to_csv(pool_path(runs), index=False)   # save after each dataset
        print(f"{name}: saved to {pool_path(runs)}")
    assert frames, "No external dataset could be read: check the sources in EXTERNAL"
    pool = pd.concat(frames, ignore_index=True)
    os.makedirs(f"{runs}/external", exist_ok=True)
    pool.to_csv(pool_path(runs), index=False)
    print(f"\nOverlap with the organizer data (Hamming distance <= {threshold}; {len(ref):,} organizer images):")
    rep = pool.assign(dup=pool.dist <= threshold).groupby("dataset").agg(images=("dup", "size"), already_in_organizer=("dup", "sum"))
    rep["share"] = (rep.already_in_organizer / rep.images).map("{:.1%}".format)
    rep["new_images"] = rep.images - rep.already_in_organizer
    print(rep.to_string())
    return pool


def sample_external(runs, pool, frac, seed, threshold=4):
    """Same fraction as the organizer subset, taken only from images NOT already in the organizer data
    (duplicates add nothing new and would carry conflicting labels, e.g. no vehicle boxes)."""
    path = f"{runs}/external/ext_sample_frac{frac}_seed{seed}.json"
    pick = json.load(open(path)) if os.path.exists(path) else {}
    for name, g in pool[pool.dist > threshold].groupby("dataset"):
        if name in pick:
            continue
        rng = random.Random(f"{seed}-{name}")   # one generator per dataset: adding a dataset leaves the others unchanged
        cand = sorted(g.member)
        pick[name] = sorted(rng.sample(cand, round(len(cand) * frac)))
    pick = {k: v for k, v in pick.items() if k in set(pool.dataset)}
    json.dump(pick, open(path, "w"))
    return pick


def external_rows(runs, work, external, pick, max_side):
    """[(local image path, labels)] for the sampled external images; re-downloads/extracts what this session lacks."""
    pool = pd.read_csv(pool_path(runs))
    labels = {(d, m): json.loads(l) for d, m, l in zip(pool.dataset, pool.member, pool.labels)}
    rows = []
    for name, ms in pick.items():
        missing = [m for m in ms if not os.path.exists(ext_image_path(work, name, m))]
        if missing:
            zp = fetch_external(name, external[name]["source"], f"{work}/zips")
            extract([(zp, m, None, ext_image_path(work, name, m), max_side, False) for m in missing], f"Extracting {name}")
        rows += [(ext_image_path(work, name, m), labels[(name, m)]) for m in ms]
    print(f"External training images: {len(rows):,} ({', '.join(f'{k}: {len(v):,}' for k, v in pick.items())})")
    return rows


def pseudo_detect(paths, cache_path, model, imgsz, low):
    """Run a large COCO-pretrained detector once over the external images; detections of car/motorcycle/bus/truck,
    airplane and boat with confidence >= low are cached on Drive as [coco_id, conf, x, y, w, h] (normalized)."""
    cache = json.load(open(cache_path)) if os.path.exists(cache_path) else {}
    todo = [p for p in paths if os.path.basename(p) not in cache]
    if todo:
        det = YOLO(model)
        classes = sorted(c for v in COCO_GROUPS.values() for c in v)
        # Pass a .txt list, not a Python list: a Python list makes Ultralytics decode every image into RAM up front
        # (runtime crash) and loses the file names. A .txt source is read one batch at a time.
        list_txt = os.path.join(os.path.dirname(todo[0]), "_pseudo_todo.txt")
        with open(list_txt, "w") as f:
            f.write("\n".join(todo) + "\n")
        for k, r in enumerate(tqdm(det.predict(list_txt, stream=True, imgsz=imgsz, conf=low, classes=classes, device=DEVICE,
                                               verbose=False, batch=16), total=len(todo), desc="Pseudo-labelling")):
            b = r.boxes
            cache[os.path.basename(r.path)] = [[int(c), round(float(s), 3), *[round(float(v), 6) for v in xywh]]
                                               for c, s, xywh in zip(b.cls, b.conf, b.xywhn)]
            if k % 500 == 499:
                json.dump(cache, open(cache_path, "w"))
        json.dump(cache, open(cache_path, "w"))
    return cache


def group_external(rows, dets, n_classes, variant, conf, low):
    """drop: remove images with any vehicle detection (conf >= low) of a class this option trains on.
    pseudo: add detections with conf >= conf as boxes; remove images with an uncertain detection (low <= conf < conf)."""
    ours = [2] if n_classes == 3 else [2, 3, 4]
    to_ours = {c: o for o in ours for c in COCO_GROUPS[o]}
    out, stat = [], Counter()
    for p, lines in rows:
        ds = [d for d in dets.get(os.path.basename(p), []) if d[0] in to_ours and d[1] >= low]
        if variant == "drop":
            if ds:
                stat["removed: vehicle detected"] += 1
                continue
            out.append((p, lines))
        else:
            if any(d[1] < conf for d in ds):
                stat["removed: uncertain detection"] += 1
                continue
            add = [f"{to_ours[d[0]]} {d[2]:.6f} {d[3]:.6f} {d[4]:.6f} {d[5]:.6f}" for d in ds]
            stat["pseudo boxes added"] += len(add)
            out.append((p, lines + add))
    stat["kept images"] = len(out)
    return out, dict(stat)
