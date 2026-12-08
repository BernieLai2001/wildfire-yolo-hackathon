"""Inference script for the Bayes Studio wildfire detection challenge.

    model = load_model("model.onnx")       # once
    detections = predict(model, image)     # image: H x W x 3 uint8 RGB, original resolution

The ONNX model is a YOLO11-style detector stored with INT8 weights. To save space in the 6 MB
limit, its box decoding (anchor grid and strides, which are constants) was cut from the graph and
is done here instead. The model has two outputs:
  dist   (1, 4, N)  distances left, top, right, bottom from each anchor point, in grid cells
  scores (1, C, N)  class probabilities (after sigmoid)
N = sum over strides s of (S / s)^2 anchor points, S = square input size.

Optional predict_config.json next to this file overrides CONFIG below (written by notebook 04).
"""
import json
import os

import cv2
import numpy as np
import onnxruntime as ort
import torch
import torchvision

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG = {
    "names": ["Fire", "Smoke", "Ground vehicle"],  # by class id; null = class not scored (dropped)
    "conf": 0.001,           # keep low-confidence boxes: COCO mAP rewards recall, the server keeps the top 100
    "iou": 0.7,              # NMS IoU threshold (per class)
    "max_det": 100,          # COCO evaluates the 100 highest-scoring detections per image
    "max_candidates": 30000,  # cap before NMS, for speed
    "strides": [8, 16, 32],
    "flip_tta": False,       # also run the left-right mirrored image and merge both before NMS (about 2x the time)
}
if os.path.exists(os.path.join(HERE, "predict_config.json")):
    with open(os.path.join(HERE, "predict_config.json")) as f:
        CONFIG.update(json.load(f))


def load_model(model_path, threads=2):
    """The server runs 4 processes with 2 CPU cores each."""
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(model_path, opts, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    size = int(inp.shape[2])
    anchors, strides = make_anchors(size, CONFIG["strides"])
    outs = [o.name for o in sess.get_outputs()]
    return {"sess": sess, "input": inp.name, "outputs": outs, "size": size, "anchors": anchors, "strides": strides}


def make_anchors(size, strides):
    """Anchor points (cell centres, in grid units) and their strides, in the order the model outputs them."""
    pts, st = [], []
    for s in strides:
        n = size // s
        ys, xs = np.meshgrid(np.arange(n, dtype=np.float32) + 0.5, np.arange(n, dtype=np.float32) + 0.5, indexing="ij")
        pts.append(np.stack([xs.ravel(), ys.ravel()], 1))
        st.append(np.full(n * n, s, np.float32))
    return np.concatenate(pts), np.concatenate(st)


def letterbox(image, size):
    """Resize keeping the aspect ratio and pad to size x size with grey (114), as Ultralytics does.
    Returns (img, scale, pad_x, pad_y)."""
    h, w = image.shape[:2]
    r = min(size / h, size / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    if (nw, nh) != (w, h):
        image = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)
    dw, dh = (size - nw) / 2, (size - nh) / 2
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    image = cv2.copyMakeBorder(image, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return image, r, left, top


def preprocess(image, size):
    img, r, px, py = letterbox(image, size)
    x = np.ascontiguousarray(img.transpose(2, 0, 1)[None], dtype=np.float32) / 255.0  # 1 x 3 x S x S, RGB, 0..1
    return x, r, px, py


def infer(model, image):
    """Run the model; return all candidate detections (before NMS) in pixels of the original image:
    boxes (K, 4) xyxy, scores (K,), class ids (K,). One box can be a candidate for several classes.
    With flip_tta the mirrored image is run too; its boxes are mirrored back and added to the candidates."""
    b, s, c = infer_once(model, image)
    if CONFIG.get("flip_tta"):
        w = image.shape[1]
        fb, fs, fc = infer_once(model, np.ascontiguousarray(image[:, ::-1]))
        fb = np.stack([w - fb[:, 2], fb[:, 1], w - fb[:, 0], fb[:, 3]], 1)
        b, s, c = np.concatenate([b, fb]), np.concatenate([s, fs]), np.concatenate([c, fc])
    return b, s, c


def infer_once(model, image):
    h, w = image.shape[:2]
    x, r, px, py = preprocess(image, model["size"])
    out = dict(zip(model["outputs"], model["sess"].run(None, {model["input"]: x})))
    dist, scores = out["dist"][0], out["scores"][0]                # (4, N), (C, N)
    names = CONFIG["names"]
    scored = [c for c in range(min(len(names), scores.shape[0])) if names[c]]
    i, j = np.nonzero(scores[scored].T > CONFIG["conf"])           # anchor index, position in `scored`
    s = scores[scored].T[i, j]
    if len(s) > CONFIG["max_candidates"]:
        top = np.argpartition(-s, CONFIG["max_candidates"])[:CONFIG["max_candidates"]]
        i, j, s = i[top], j[top], s[top]
    a, st = model["anchors"][i], model["strides"][i][:, None]
    d = dist[:, i].T
    boxes = np.concatenate([a - d[:, :2], a + d[:, 2:]], 1) * st   # xyxy in input pixels
    boxes[:, [0, 2]] = ((boxes[:, [0, 2]] - px) / r).clip(0, w)
    boxes[:, [1, 3]] = ((boxes[:, [1, 3]] - py) / r).clip(0, h)
    return boxes, s.astype(np.float32), np.asarray(scored)[j]


def postprocess(boxes, scores, classes, iou=None, max_det=None):
    """Per-class NMS, keep the best max_det, format for the server."""
    iou = CONFIG["iou"] if iou is None else iou
    max_det = CONFIG["max_det"] if max_det is None else max_det
    if not len(scores):
        return []
    keep = torchvision.ops.batched_nms(torch.from_numpy(boxes).float(), torch.from_numpy(scores),
                                       torch.from_numpy(classes.astype(np.int64)), iou)[:max_det].numpy()
    names = CONFIG["names"]
    return [{"label": names[int(classes[k])], "box": [float(v) for v in boxes[k]], "score": float(scores[k])}
            for k in keep if boxes[k, 2] > boxes[k, 0] and boxes[k, 3] > boxes[k, 1]]


def predict(model, image):
    return postprocess(*infer(model, image))
