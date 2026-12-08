# ===== Tuning helpers: a wider model that fits the size limit, ONNX INT8 export, scoring like the server =====
import subprocess, sys
from ultralytics.nn.tasks import DetectionModel, yaml_model_load


def wide_yaml(width, path, base="yolo11n.yaml"):
    """YOLO11 with a custom width. YOLO11n and YOLO11s share the same depth (0.50) and differ only in width
    (0.25 vs 0.50), so any width in between gives the same layers as YOLO11s with fewer channels."""
    d = yaml_model_load(base)
    d = {k: v for k, v in d.items() if k not in ("scale", "yaml_file", "ch")}
    d["scales"] = {"n": [0.50, float(width), 1024]}
    with open(path, "w") as f:
        yaml.safe_dump(d, f, sort_keys=False)
    return path


def n_params(cfg, nc):
    m = DetectionModel(cfg, nc=nc, verbose=False)
    return sum(p.numel() for p in m.parameters())


def choose_width(budget, nc, work):
    """Widest model with at most `budget` parameters. In INT8 every weight is 1 byte, so the file is roughly
    params bytes plus some overhead; the real file size is checked after export (section 6)."""
    os.makedirs(work, exist_ok=True)
    best = None
    for k in range(8, 17):  # widths 0.25 ... 0.50 in steps of 1/32
        w = k / 32
        cfg = wide_yaml(w, f"{work}/wildfire-wide-{k}.yaml")
        try:
            n = n_params(cfg, nc)
        except RuntimeError:  # the attention block needs its channel count to split evenly into heads
            print(f"  width {w:.4f}: not a valid layer layout, skipped")
            continue
        print(f"  width {w:.4f}: {n / 1e6:.2f} M parameters")
        if n <= budget:
            best = (w, n, cfg)
    assert best, "Even width 0.25 (YOLO11n) is over the budget"
    print(f"-> width {best[0]:.4f}, {best[1] / 1e6:.2f} M parameters")
    return best


def sliced_init(cfg, donor, out):
    """Start the wider model from a pretrained YOLO11s by keeping the first channels of every layer
    (same layer names, fewer channels). Not as good as real pretraining, but far better than random weights
    in a 20-epoch run. Saved as a normal checkpoint, so training transfers it like any pretrained model."""
    m = DetectionModel(cfg, nc=80, verbose=False)
    src = YOLO(donor).model.float().state_dict()
    sd, n = m.state_dict(), 0
    for k, v in sd.items():
        s = src.get(k)
        if s is not None and s.dim() == v.dim() and all(a >= b for a, b in zip(s.shape, v.shape)):
            sd[k] = s[tuple(slice(0, b) for b in v.shape)].clone()
            n += 1
    m.load_state_dict(sd)
    torch.save({"model": m, "train_args": {}}, out)
    print(f"Initialized {n} of {len(sd)} tensors from {donor} -> {out}")
    return out



_EXPORT_CODE = """
import sys
from ultralytics import YOLO
w, imgsz = sys.argv[1], int(sys.argv[2])
print("EXPORTED=" + str(YOLO(w).export(format="onnx", imgsz=imgsz, opset=17, simplify=True, batch=1, dynamic=False)))
"""


def export_onnx(name, weights, imgsz, work):
    """Full-precision ONNX export (separate process: the first export installs packages, which only take effect
    in a fresh process, so it retries once). Returns the path of the .onnx file."""
    d = f"{work}/onnx/{name}"
    os.makedirs(d, exist_ok=True)
    w = shutil.copy(weights, f"{d}/{name}.pt")  # own copy, so exports of the same weights at other sizes do not overwrite each other
    for attempt in (1, 2):
        r = subprocess.run([sys.executable, "-c", _EXPORT_CODE, w, str(imgsz)], capture_output=True, text=True)
        out = [l.split("=", 1)[1] for l in r.stdout.splitlines() if l.startswith("EXPORTED=")]
        if r.returncode == 0 and out:
            return out[0]
        print(f"{name}: export attempt {attempt} failed:\n" + (r.stdout + r.stderr)[-1500:])
    raise RuntimeError(f"{name}: ONNX export failed twice, see the log above")


def _head_index(model):
    import re
    ids = [int(m.group(1)) for n in model.graph.node for m in [re.match(r"/model\.(\d+)/", n.name)] if m]
    assert ids, "Unexpected ONNX node names (expected /model.<i>/...)"
    return max(ids)


def cut_decode(src, dst):
    """Remove the box decoding (anchor grid x strides: large float constants, ~0.4 MB at 960) from the graph.
    New outputs: dist (1, 4, N) = DFL distances in grid cells, scores (1, C, N) = class probabilities.
    predict.py rebuilds the anchors and decodes, with the same arithmetic."""
    import onnx
    from onnx import helper
    m = onnx.load(src)
    h = _head_index(m)
    names = {n.name: n for n in m.graph.node}
    dist_node, cls_node = names.get(f"/model.{h}/dfl/Reshape_1"), names.get(f"/model.{h}/Sigmoid")
    assert dist_node is not None and cls_node is not None, "DFL or class Sigmoid node not found in the ONNX graph"
    tmp = dst + ".tmp.onnx"
    onnx.utils.extract_model(src, tmp, [m.graph.input[0].name], [dist_node.output[0], cls_node.output[0]])
    c = onnx.load(tmp)
    os.remove(tmp)
    ren = {dist_node.output[0]: "dist", cls_node.output[0]: "scores"}
    for n in c.graph.node:
        n.output[:] = [ren.get(o, o) for o in n.output]
        n.input[:] = [ren.get(i, i) for i in n.input]
    for o in c.graph.output:
        o.name = ren.get(o.name, o.name)
    c.metadata_props.extend(m.metadata_props)
    onnx.save(c, dst)
    return dst


def load_predict(path):
    """Import a predict.py file as a module (fresh each time, so its predict_config.json is re-read)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(f"predict_{abs(hash(path))}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _Calib:
    """Calibration images for onnxruntime, preprocessed exactly as predict.py does at test time."""

    def __init__(self, pred, paths, size, input_name):
        self.pred, self.paths, self.size, self.name, self.i = pred, paths, size, input_name, 0

    def get_next(self):
        if self.i >= len(self.paths):
            return None
        im = np.array(Image.open(self.paths[self.i]).convert("RGB"))
        self.i += 1
        return {self.name: self.pred.preprocess(im, self.size)[0]}


def quantize_int8(src, dst, calib_paths, predict_py, per_channel=True):
    """Static INT8 quantization (QDQ format, as the starting kit recommends).
    - Backbone, neck and the first layers of the head: INT8 weights AND INT8 activations, calibrated on training images.
    - Last layer of each head branch and the DFL: INT8 weights, float activations ("weight-only"). Box coordinates
      and scores keep full resolution; 8-bit activations there cost a lot of mAP@0.5:0.95. Every Conv weight in
      the file is INT8, so the model counts as INT8 under the competition rules.
    - DFL weights are the integers 0..15: stored with scale 1, exactly.
    - Activations are signed INT8 (S8S8). With unsigned activations (U8S8), onnxruntime on x86 CPUs without VNNI
      (e.g. the scoring Docker image on an AVX2 machine) saturates intermediate sums: in a test the error against
      FP32 grew by a third and results differed between machines. S8S8 gave the same error on x86 and ARM."""
    import re
    import onnx
    from onnx import helper, numpy_helper
    from onnxruntime.quantization import QuantFormat, QuantType, quantize_static
    m = onnx.load(src)
    h = _head_index(m)
    keep_q = re.compile(rf"^/model\.{h}/cv[23]\.\d+/cv[23]\.\d+\.[01]/")
    exclude = [n.name for n in m.graph.node if n.name.startswith(f"/model.{h}/") and not keep_q.match(n.name)]
    paths = list(calib_paths)
    group = 16
    if len(paths) % group == 0:  # onnxruntime fails when the last group of calibration outputs is empty
        paths = paths[:-1]
    pred = load_predict(predict_py)
    size = m.graph.input[0].type.tensor_type.shape.dim[2].dim_value
    quantize_static(src, dst, _Calib(pred, paths, size, m.graph.input[0].name), quant_format=QuantFormat.QDQ,
                    per_channel=per_channel, weight_type=QuantType.QInt8, activation_type=QuantType.QInt8,
                    nodes_to_exclude=exclude, extra_options={"CalibMaxIntermediateOutputs": group})
    q = onnx.load(dst)
    g = q.graph
    inits = {t.name: t for t in g.initializer}
    n_wo = 0
    for node in list(g.node):
        if node.op_type != "Conv" or node.input[1] not in inits or inits[node.input[1]].data_type != onnx.TensorProto.FLOAT:
            continue
        w = numpy_helper.to_array(inits[node.input[1]]).astype(np.float64)
        if np.all(w == np.rint(w)) and np.abs(w).max() <= 127:
            scale = np.ones(w.shape[0])
        else:
            scale = np.maximum(np.abs(w).reshape(w.shape[0], -1).max(1), 1e-12) / 127.0
        qw = np.clip(np.rint(w / scale.reshape(-1, *[1] * (w.ndim - 1))), -127, 127).astype(np.int8)
        b = node.input[1]
        g.initializer.extend([numpy_helper.from_array(qw, b + "_int8"), numpy_helper.from_array(scale.astype(np.float32), b + "_scale"),
                              numpy_helper.from_array(np.zeros(len(scale), np.int8), b + "_zp")])
        g.node.insert(list(g.node).index(node), helper.make_node(
            "DequantizeLinear", [b + "_int8", b + "_scale", b + "_zp"], [b + "_dq"], axis=0, name=b + "_DequantizeLinear"))
        node.input[1] = b + "_dq"
        n_wo += 1
    used = {i for nd in g.node for i in nd.input}
    kept = [t for t in g.initializer if t.name in used]
    del g.initializer[:]
    g.initializer.extend(kept)
    del q.metadata_props[:]
    q.metadata_props.extend(m.metadata_props)
    onnx.checker.check_model(q)
    onnx.save(q, dst)
    print(f"INT8: {len(exclude)} head nodes kept at float activations, {n_wo} of their Conv weights stored weight-only INT8 -> {dst}")
    return dst


def coco_ground_truth(data_yaml, out_json, server_names=("Fire", "Smoke", "Ground vehicle")):
    """COCO annotations of the validation split (scored classes only), in the format the server scores with."""
    root = os.path.dirname(data_yaml)
    img_dir = f"{root}/val/images"
    images, anns = [], []
    for k, f in enumerate(sorted(os.listdir(img_dir)), 1):
        with Image.open(f"{img_dir}/{f}") as im:
            W, H = im.size
        images.append({"id": k, "file_name": f, "width": W, "height": H})
        lab = f"{root}/val/labels/{os.path.splitext(f)[0]}.txt"
        for line in (open(lab).read().split("\n") if os.path.exists(lab) else []):
            p = line.split()
            if not p or int(float(p[0])) not in SCORED:
                continue
            c, x, y, w, h = int(float(p[0])), *map(float, p[1:5])
            anns.append({"id": len(anns) + 1, "image_id": k, "category_id": c + 1, "iscrowd": 0, "area": w * W * h * H,
                         "bbox": [(x - w / 2) * W, (y - h / 2) * H, w * W, h * H]})
    cats = [{"id": c + 1, "name": server_names[c]} for c in SCORED]
    json.dump({"images": images, "annotations": anns, "categories": cats}, open(out_json, "w"))
    return out_json, img_dir


def score_like_server(model_path, predict_py, img_dir, coco_json, ious=(None,), threads=None):
    """Run predict.py exactly as the server does (one image at a time, original resolution) and score with
    pycocotools like platform/score.py. The model runs once; NMS is redone for every IoU threshold in `ious`
    (None = the value in predict_config.json). Returns {iou: {"mAP50-95", "mAP50", per-class AP50-95, "ms"}}."""
    import contextlib, io as _io, time as _t
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    pred = load_predict(predict_py)
    model = pred.load_model(model_path, threads=threads or os.cpu_count())
    with contextlib.redirect_stdout(_io.StringIO()):
        gt = COCO(coco_json)
    cands, ms = {}, []
    for im_info in tqdm(gt.dataset["images"], desc=f"Scoring {os.path.basename(model_path)}"):
        image = np.array(Image.open(f"{img_dir}/{im_info['file_name']}").convert("RGB"))
        t0 = _t.perf_counter()
        cands[im_info["id"]] = pred.infer(model, image)
        ms.append((_t.perf_counter() - t0) * 1000)
    cat_of = {c["name"]: c["id"] for c in gt.dataset["categories"]}
    out = {}
    for iou in ious:
        res = []
        for img_id, c in cands.items():
            for d in pred.postprocess(*c, iou=iou):
                x1, y1, x2, y2 = d["box"]
                res.append({"image_id": img_id, "category_id": cat_of[d["label"]], "bbox": [x1, y1, x2 - x1, y2 - y1], "score": d["score"]})
        row = {"mAP50-95": 0.0, "mAP50": 0.0}
        if res:
            with contextlib.redirect_stdout(_io.StringIO()):
                ev = COCOeval(gt, gt.loadRes(res), iouType="bbox")
                ev.evaluate()
                ev.accumulate()
                ev.summarize()
            row = {"mAP50-95": float(ev.stats[0]), "mAP50": float(ev.stats[1])}
            for k, cid in enumerate(ev.params.catIds):  # per class: mean precision over IoUs and recall, area all, 100 dets
                pr = ev.eval["precision"][:, :, k, 0, -1]
                row[f"AP50-95 {gt.cats[cid]['name']}"] = float(pr[pr > -1].mean()) if (pr > -1).any() else float("nan")
        row["ms/image"] = float(np.median(ms))
        out[iou if iou is not None else pred.CONFIG["iou"]] = row
    return out


def write_submission(out_dir, model_path, predict_py, config):
    """Submission folder: predict.py + predict_config.json + model.onnx (+ submission.zip next to it)."""
    import zipfile as _zf
    shutil.rmtree(out_dir, ignore_errors=True)
    os.makedirs(out_dir)
    shutil.copy(predict_py, f"{out_dir}/predict.py")
    json.dump(config, open(f"{out_dir}/predict_config.json", "w"), indent=2)
    shutil.copy(model_path, f"{out_dir}/model.onnx")
    total = sum(os.path.getsize(f"{out_dir}/{f}") for f in os.listdir(out_dir))
    with _zf.ZipFile(f"{out_dir}.zip", "w", _zf.ZIP_DEFLATED) as z:
        for f in sorted(os.listdir(out_dir)):
            z.write(f"{out_dir}/{f}", f)
    return total


def int8_report(model_path, kit_dir):
    """The server's own INT8 check (starting kit platform/model_checks.py), if the kit is available."""
    mc_path = f"{kit_dir}/platform/model_checks.py"
    if not os.path.exists(mc_path):
        return {"int8_fraction": None, "int8_check": "starting kit not found"}
    mc = load_predict(mc_path)
    rep, problem = mc.int8_summary(model_path)
    return {"int8_fraction": rep.get("int8_fraction"), "int8_check": problem or "counted as INT8"}
