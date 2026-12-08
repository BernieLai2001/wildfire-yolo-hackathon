# ===== Full-scale training on Kaggle: find the inputs, pre-resize to the training size, train across sessions =====
import glob, json, os, random, shutil, time

import yaml
from multiprocessing import get_context

from PIL import Image
from tqdm.auto import tqdm

Image.MAX_IMAGE_PIXELS = None
SESSION_START = globals().get("SESSION_START", time.time())


# ---------------- Inputs ----------------
def find_split_dirs(root="/kaggle/input", split="train", exclude=()):
    """Every <...>/<split>/images folder with a sibling labels folder, wherever Kaggle mounted it
    (the mount layout differs between dataset versions and Kaggle updates)."""
    found = []
    for d, subdirs, _ in os.walk(root, followlinks=True):
        if any(x in d for x in exclude):
            subdirs[:] = []
            continue
        if os.path.basename(d) == split and "images" in subdirs and "labels" in subdirs:
            found.append(d)
            subdirs[:] = []   # do not descend into the images folder itself (hundreds of thousands of files)
    return sorted(found)


def find_resume(root="/kaggle/input", run_name="full"):
    """resume.pt of an earlier session (that session's output, added as an input). The one with the most epochs wins."""
    best, best_ep = None, -1
    for p in glob.glob(f"{root}/**/{run_name}/weights/resume.pt", recursive=True):
        csv = os.path.join(os.path.dirname(os.path.dirname(p)), "results.csv")
        ep = sum(1 for _ in open(csv)) - 1 if os.path.exists(csv) else 0
        if ep > best_ep:
            best, best_ep = p, ep
    return best, best_ep


def free_gb(path):
    return shutil.disk_usage(path).free / 1e9


def pick_work_dir(candidates=("/kaggle/temp", "/kaggle/tmp", "/tmp")):
    """Largest scratch disk that is not /kaggle/working (the working folder is saved as output, capped at ~20 GB)."""
    ok = []
    for c in candidates:
        try:
            os.makedirs(c, exist_ok=True)
            ok.append((free_gb(c), c))
        except OSError:
            pass
    return max(ok)[1]


# ---------------- Pre-resize to the training size ----------------
def _resize_one(task):
    """task = (src image, src label, dst image, dst label, target long side, quality, keep class ids or None)."""
    src, src_lab, dst, dst_lab, side, quality, keep = task
    try:
        if not os.path.exists(dst_lab):
            lines = open(src_lab).read().split("\n") if os.path.exists(src_lab) else []
            lines = [l for l in lines if l.split() and (keep is None or int(float(l.split()[0])) in keep)]
            with open(dst_lab, "w") as f:
                f.write("".join(l + "\n" for l in lines))
        if os.path.exists(dst):
            return 0
        with Image.open(src) as im:
            if max(im.size) <= side and im.format == "JPEG" and im.mode == "RGB":
                shutil.copyfile(src, dst)   # already small: no re-encoding
                return 0
            im.draft("RGB", (side, side))   # JPEG: decode directly at 1/2, 1/4 or 1/8 size (stays >= side)
            im = im.convert("RGB")
            if max(im.size) > side:
                s = side / max(im.size)
                im = im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.Resampling.BILINEAR,
                               reducing_gap=3.0)
            im.save(dst, quality=quality)
        return 0
    except Exception as e:  # a broken image must not stop the whole run; it is skipped and counted
        for p in (dst, dst_lab):
            if os.path.exists(p):
                os.remove(p)
        return f"{src}: {e}"


def list_images(split_dir):
    d = f"{split_dir}/images"
    return sorted(os.path.join(d, f) for f in os.listdir(d) if f.lower().endswith((".jpg", ".jpeg", ".png")))


def plan_resize(split_dirs, out_root, out_split, side, quality, keep, fraction=1.0, seed=0, limit=None, pick=None):
    """Tasks that rewrite each input split folder into out_root/<input k>/<out_split>/{images,labels}.
    pick: optional set of source image paths to keep (e.g. the validation subset)."""
    tasks, rng = [], random.Random(seed)
    for k, sd in enumerate(split_dirs):
        imgs = list_images(sd)
        if pick is not None:
            imgs = [p for p in imgs if p in pick]
        if fraction < 1.0:
            imgs = sorted(rng.sample(imgs, int(len(imgs) * fraction)))
        od = f"{out_root}/in{k}/{out_split}"
        os.makedirs(f"{od}/images", exist_ok=True)
        os.makedirs(f"{od}/labels", exist_ok=True)
        for p in imgs:
            stem = os.path.splitext(os.path.basename(p))[0]
            tasks.append((p, f"{sd}/labels/{stem}.txt", f"{od}/images/{stem}.jpg", f"{od}/labels/{stem}.txt",
                          side, quality, keep))
    if limit is not None:
        tasks = random.Random(seed).sample(tasks, min(limit, len(tasks)))
    return tasks


def run_resize(tasks, desc, workers=None):
    workers = workers or os.cpu_count() or 2
    errors = []
    with get_context("fork").Pool(workers) as pool:
        for r in tqdm(pool.imap_unordered(_resize_one, tasks, chunksize=64), total=len(tasks), desc=desc,
                      mininterval=30):
            if r:
                errors.append(r)
    if errors:
        print(f"{len(errors)} images could not be read and were skipped, e.g. {errors[:3]}")
    return errors


def estimate_size(split_dirs, side, quality, keep, n=600, work="/tmp/_size_probe"):
    """Resize a random sample to measure GB per image and images per second on this machine."""
    shutil.rmtree(work, ignore_errors=True)
    tasks = plan_resize(split_dirs, work, "probe", side, quality, keep, limit=n)
    t0 = time.time()
    run_resize(tasks, "Measuring")
    sec = time.time() - t0
    size = sum(os.path.getsize(t[2]) for t in tasks if os.path.exists(t[2]))
    shutil.rmtree(work, ignore_errors=True)
    return size / 1e9 / len(tasks), len(tasks) / max(sec, 1e-6)


def write_data_yaml(path, train_roots, val_root, names):
    """data.yaml with one train folder per input part (no name clashes) and the validation folder(s)."""
    train = sorted(p for r in train_roots for p in glob.glob(f"{r}/in*/*/images"))
    val = sorted(glob.glob(f"{val_root}/in*/*/images"))
    assert train and val, "No resized training or validation images found"
    with open(path, "w") as f:
        yaml.safe_dump({"path": os.path.dirname(path), "train": train, "val": val, "names": dict(names)}, f, sort_keys=False)
    return path


def sample_val(val_dirs, n, seed=0):
    """A fixed random subset of the validation images for the per-epoch check (full validation takes too long)."""
    imgs = [p for d in val_dirs for p in list_images(d)]
    return sorted(random.Random(seed).sample(imgs, min(n, len(imgs))))


# ---------------- Training across Kaggle sessions ----------------
def session_hours():
    return (time.time() - SESSION_START) / 3600


def add_session_callbacks(model, run_dir, limit_hours, final_margin_hours):
    """After every saved epoch: copy last.pt to resume.pt (Ultralytics strips the optimizer from last.pt when training
    ends, which makes last.pt unusable for resuming). Before the next epoch would run past the session limit, stop
    cleanly so the output (with resume.pt) is saved by Kaggle."""
    state = {"t": time.time(), "epoch_h": None}

    def on_model_save(trainer):
        last = os.path.join(trainer.save_dir, "weights", "last.pt")
        if os.path.exists(last):
            shutil.copyfile(last, last + ".tmp")
            os.replace(last + ".tmp", os.path.join(trainer.save_dir, "weights", "resume.pt"))

    def on_fit_epoch_end(trainer):
        now = time.time()
        h = (now - state["t"]) / 3600
        state["t"] = now
        state["epoch_h"] = h   # the first value also includes setup time, so it errs on the safe side
        left = limit_hours - session_hours()
        if not trainer.stop and left < state["epoch_h"] * 1.15 + final_margin_hours:
            print(f"\n[session] {session_hours():.2f} h used, {left:.2f} h left, one epoch takes {state['epoch_h']:.2f} h: "
                  f"stopping after epoch {trainer.epoch + 1} so this session's output is saved. "
                  "Continue in a new session (see the notebook's instructions).")
            trainer.stop = True

    model.add_callback("on_model_save", on_model_save)
    model.add_callback("on_fit_epoch_end", on_fit_epoch_end)


def epochs_done(run_dir):
    csv = f"{run_dir}/results.csv"
    return sum(1 for _ in open(csv)) - 1 if os.path.exists(csv) else 0
