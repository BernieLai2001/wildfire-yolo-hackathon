"""Live demo: run the submission (predict.py + model.onnx, exactly as the server runs it) on images or a video and
show the detections with class and confidence score, one image at a time.

    python live_demo.py PATH [PATH ...] [--sub FOLDER] [--show 0.30] [--save OUT_DIR] [--no-window]

PATH: image files, folders of images, or a video file (.mp4 / .mov / .avi).
Keys (images): space or right arrow = next, left arrow = previous, s = save this image, q or Esc = quit.
Keys (video):  space = pause / play, q or Esc = quit.
Boxes are drawn from --show on (default 0.30); the server itself keeps every box down to 0.001.
"""
import argparse
import importlib.util
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
COLORS = {"Fire": (40, 40, 255), "Smoke": (255, 160, 40), "Ground vehicle": (40, 200, 40)}   # BGR
IMAGE_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
VIDEO_EXT = (".mp4", ".mov", ".avi", ".mkv", ".m4v")
MAX_W, MAX_H = 1400, 860          # window size limit (the image is scaled down to fit, never up)
LEFT, RIGHT = {2424832, 63234, 65361, ord("a")}, {2555904, 63235, 65363, ord("d"), ord(" ")}
QUIT = {ord("q"), 27}


def load_submission(folder):
    spec = importlib.util.spec_from_file_location("predict", os.path.join(folder, "predict.py"))
    pred = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pred)
    return pred, pred.load_model(os.path.join(folder, "model.onnx"))


def detect(pred, model, bgr, show):
    t = time.perf_counter()
    det = pred.predict(model, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    return [d for d in det if d["score"] >= show], (time.perf_counter() - t) * 1000


def draw(bgr, det, banner):
    out = bgr.copy()
    t = max(2, round(max(out.shape[:2]) / 400))
    for d in sorted(det, key=lambda d: d["score"]):            # highest score drawn last, on top
        b = [int(v) for v in d["box"]]
        col = COLORS.get(d["label"], (200, 200, 200))
        cv2.rectangle(out, (b[0], b[1]), (b[2], b[3]), col, t)
        txt = f"{d['label']} {d['score']:.2f}"
        fs, th_ = 0.4 * t, max(1, t // 2)
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, fs, th_)
        y0 = b[1] if b[1] - th - 6 >= 0 else b[1] + th + 6     # label inside the box if it would leave the top
        x0 = max(0, min(b[0], out.shape[1] - tw - 4))           # shifted left if it would leave the right edge
        cv2.rectangle(out, (x0, y0 - th - 6), (x0 + tw + 4, y0), col, -1)
        cv2.putText(out, txt, (x0 + 2, y0 - 4), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), th_, cv2.LINE_AA)
    s = min(1.0, MAX_W / out.shape[1], MAX_H / out.shape[0])
    if s < 1:
        out = cv2.resize(out, (int(out.shape[1] * s), int(out.shape[0] * s)), interpolation=cv2.INTER_AREA)
    lines = banner.split("  |  ", 1)       # line 1: image name; line 2: what was found and how long it took
    fs = 0.55
    for ln in lines:                       # shrink the text until every line fits the image width
        while fs > 0.3 and cv2.getTextSize(ln, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)[0][0] > out.shape[1] - 16:
            fs -= 0.05
    step = int(30 * fs / 0.55)
    bar = np.full((step * len(lines) + 8, out.shape[1], 3), 30, np.uint8)
    for j, ln in enumerate(lines):
        cv2.putText(bar, ln, (8, step * (j + 1) - 4), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([bar, out])


def summary(det):
    n = {c: sum(d["label"] == c for d in det) for c in COLORS}
    return ", ".join(f"{v} {k.lower()}" for k, v in n.items() if v) or "nothing found"


def collect(paths):
    images, videos = [], []
    for p in paths:
        if os.path.isdir(p):
            images += sorted(os.path.join(p, f) for f in os.listdir(p) if f.lower().endswith(IMAGE_EXT))
        elif p.lower().endswith(VIDEO_EXT):
            videos.append(p)
        elif p.lower().endswith(IMAGE_EXT):
            images.append(p)
        else:
            print(f"skipped (not an image, folder or video): {p}")
    return images, videos


def run_images(images, pred, model, args, win):
    i, cache = 0, {}
    while 0 <= i < len(images):
        if i not in cache:
            bgr = cv2.imread(images[i])
            if bgr is None:
                print(f"cannot read {images[i]}")
                images.pop(i)
                continue
            det, ms = detect(pred, model, bgr, args.show)
            banner = f"[{i + 1}/{len(images)}] {os.path.basename(images[i])[:60]}  |  {summary(det)}  |  {ms:.0f} ms on CPU"
            cache[i] = draw(bgr, det, banner)
            print(banner)
            if args.save:
                cv2.imwrite(os.path.join(args.save, os.path.basename(images[i])), cache[i])
        if not win:
            i += 1
            continue
        cv2.imshow(win, cache[i])
        k = cv2.waitKeyEx(0)
        if k in QUIT or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            return False
        if k in LEFT:
            i = max(0, i - 1)
        elif k in RIGHT:
            i += 1
        elif k == ord("s"):
            os.makedirs(args.save or "demo_out", exist_ok=True)
            f = os.path.join(args.save or "demo_out", os.path.basename(images[i]))
            cv2.imwrite(f, cache[i])
            print("saved", f)
    return True


def run_video(path, pred, model, args, win):
    cap = cv2.VideoCapture(path)
    writer, n = None, 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        n += 1
        det, ms = detect(pred, model, bgr, args.show)
        frame = draw(bgr, det, f"{os.path.basename(path)}  frame {n}  |  {summary(det)}  |  {ms:.0f} ms on CPU")
        if args.save:
            if writer is None:
                fps = cap.get(cv2.CAP_PROP_FPS) or 25
                out = os.path.join(args.save, os.path.splitext(os.path.basename(path))[0] + "_detections.mp4")
                writer = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (frame.shape[1], frame.shape[0]))
                print("writing", out)
            writer.write(frame)
        if win:
            cv2.imshow(win, frame)
            k = cv2.waitKey(1) & 0xFF
            if k == ord(" "):
                k = cv2.waitKey(0) & 0xFF
            if k in QUIT:
                break
    cap.release()
    if writer:
        writer.release()
    print(f"{path}: {n} frames")
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", help="images, folders of images, or video files")
    ap.add_argument("--sub", default=os.path.join(HERE, "submission"), help="folder with predict.py and model.onnx")
    ap.add_argument("--show", type=float, default=0.30, help="draw boxes with at least this score")
    ap.add_argument("--save", help="also write the drawn images / video to this folder")
    ap.add_argument("--no-window", action="store_true", help="do not open a window (use with --save)")
    args = ap.parse_args()

    images, videos = collect(args.paths)
    if not images and not videos:
        sys.exit("No images or videos found.")
    if args.save:
        os.makedirs(args.save, exist_ok=True)
    pred, model = load_submission(args.sub)
    print(f"Model: {os.path.join(args.sub, 'model.onnx')} "
          f"({os.path.getsize(os.path.join(args.sub, 'model.onnx')) / 1e6:.2f} MB). "
          f"{len(images)} images, {len(videos)} videos. Boxes shown from score {args.show:.2f}.")
    win = None if args.no_window else "Wildfire detector (space / arrows: next, q: quit)"
    if win:
        cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    go = run_images(images, pred, model, args, win) if images else True
    for v in videos if go else []:
        run_video(v, pred, model, args, win)
    if win:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
