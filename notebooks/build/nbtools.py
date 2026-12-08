"""Tiny helpers to assemble notebooks from markdown/code strings."""
import json


class NB:
    def __init__(self):
        self.cells = []

    def md(self, s):
        self.cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)})

    def code(self, s):
        self.cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                           "source": s.strip("\n").splitlines(True)})

    def save(self, path, gpu=True):
        meta = {"kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"},
                "colab": {"provenance": []}}
        if gpu:
            meta["accelerator"] = "GPU"
        json.dump({"cells": self.cells, "metadata": meta, "nbformat": 4, "nbformat_minor": 5},
                  open(path, "w"), ensure_ascii=False, indent=1)
        print("ok", path, len(self.cells), "cells")


SETUP = '''
import os, sys, subprocess
IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ultralytics", "imagehash"], check=True)
    import shutil
    if shutil.which("nvidia-smi"):
        print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                             capture_output=True, text=True).stdout)
    else:
        print("No GPU (CPU runtime): fine for CPU-only parts; GPU training needs a GPU runtime")
assert os.path.exists(ZIP_PATH), f"File not found: {ZIP_PATH}"
os.makedirs(RUNS, exist_ok=True)
'''
