"""Fine-tune a finished model for a few more epochs on the images it has not seen (the 40% kept back), with a small
learning rate and no warm-up, so the trained weights are refined rather than disturbed. The original best.pt is not
touched: both are scored by export.py, which keeps the better one. Run through finetune.sbatch.

    python finetune.py [epochs] [hours] [src=best.pt] [data=data.yaml] [name=run_name] [lr0=0.002] [lrf=0.1] [cos=0/1] [patience=100] [close_mosaic=1]
defaults: 3 epochs, stop after 4 hours at the latest, the main model on the 40% kept back"""
import json, os, sys
from common import CFG, DATA_ROOT, RUNS, CPUS, SESSION_START, load_libs

load_libs(globals())
POS = [a for a in sys.argv[1:] if "=" not in a]
OPT = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
EPOCHS = int(POS[0]) if len(POS) > 0 else 3
HOURS = float(POS[1]) if len(POS) > 1 else 4.0
SRC = OPT.get("src", f"{RUNS}/{CFG['run_name']}/weights/best.pt")
NAME = OPT.get("name", f"{CFG['run_name']}_ft")
RUN_DIR = f"{RUNS}/{NAME}"
DATA = OPT.get("data", f"{DATA_ROOT}/data_finetune.yaml")
LR0 = float(OPT.get("lr0", 0.002))
assert os.path.exists(SRC), f"{SRC} not found: the main training has not saved a model yet"
assert os.path.exists(DATA), f"{DATA} not found"
print(f"GPU: {torch.cuda.get_device_name(0)} | fine-tuning {SRC} on {DATA} for {EPOCHS} epochs (lr0 {LR0}), "
      f"at most {HOURS} h -> {RUN_DIR}")

resume_pt = f"{RUN_DIR}/weights/resume.pt"
if os.path.exists(resume_pt):   # an interrupted fine-tune continues where it stopped
    print(f"Continuing from {resume_pt}")
    model = YOLO(resume_pt)
    add_session_callbacks(model, RUN_DIR, HOURS, 0.25)
    model.train(resume=True, data=DATA, save_dir=RUN_DIR, workers=CPUS, device=0)
else:
    model = YOLO(SRC)
    add_session_callbacks(model, RUN_DIR, HOURS, 0.25)
    model.train(data=DATA, epochs=EPOCHS, imgsz=int(OPT.get("imgsz", CFG["imgsz"])), batch=CFG["batch"], project=RUNS, name=NAME, exist_ok=True,
                optimizer="SGD", lr0=LR0, lrf=float(OPT.get("lrf", 0.1)), momentum=0.937, warmup_epochs=0, warmup_bias_lr=0.0, close_mosaic=int(OPT.get("close_mosaic", 1)), patience=int(OPT.get("patience", 100)), cos_lr=OPT.get("cos", "0") == "1",
                plots=False, deterministic=False, seed=0, workers=CPUS, device=0)
done = epochs_done(RUN_DIR)
print(f"Fine-tuning: {done} of {EPOCHS} epochs done. Model: {RUN_DIR}/weights/best.pt")
json.dump({"source": SRC, "epochs_done": done, "epochs": EPOCHS}, open(f"{RUNS}/{NAME}_status.json", "w"))
