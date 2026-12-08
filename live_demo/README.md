# Live demo

Runs the submission (`predict.py` + `model.onnx`, exactly as the scoring server runs it) on your own images or a video
and shows the boxes with class and confidence score.

```bash
python3 -m venv .venv && .venv/bin/pip install onnxruntime opencv-python numpy torch torchvision
# put predict.py, model.onnx and predict_config.json from the submission zip in ./submission
.venv/bin/python live_demo.py demo_raw/            # a folder of images
.venv/bin/python live_demo.py clip.mp4             # a video
.venv/bin/python live_demo.py demo_raw/ --save out --no-window   # only write the drawn images
```

Keys: space or right arrow = next image, left arrow = previous, `s` = save, `q` / Esc = quit (video: space = pause).
Boxes are shown from score 0.30 (`--show`); the server keeps every box down to 0.001 for mAP.
Use images the model never saw (for example held-out validation images), and credit any outside source on the slide.
