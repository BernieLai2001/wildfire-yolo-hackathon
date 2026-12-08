"""Train (or continue) the full-scale run on one GPU. Stops cleanly before the job's time limit and keeps resume.pt;
03_train.sbatch then submits the next job, which continues from there. Writes status.json for the job script."""
import json, os, shutil
from common import CFG, DATA_ROOT, RUNS, CPUS, SESSION_START, load_libs, class_names

load_libs(globals())
RUN_DIR = f"{RUNS}/{CFG['run_name']}"
DATA = f"{DATA_ROOT}/data.yaml"
FULL = f"{DATA_ROOT}/data_fullval.yaml"
assert os.path.exists(DATA), f"{DATA} not found: run 02_prepare.sbatch first"
os.makedirs(RUNS, exist_ok=True)
finished_flag = f"{RUN_DIR}/finished.json"
status = {"finished": os.path.exists(finished_flag)}
print(f"GPU: {torch.cuda.get_device_name(0)} | CPU workers: {CPUS} | run folder: {RUN_DIR}")

if not status["finished"]:
    before = epochs_done(RUN_DIR)
    resume_pt = f"{RUN_DIR}/weights/resume.pt"
    if os.path.exists(resume_pt):
        print(f"Continuing from {resume_pt} ({before} of {CFG['epochs']} epochs done)")
        model = YOLO(resume_pt)
        add_session_callbacks(model, RUN_DIR, CFG["job_limit_hours"], CFG["final_margin_hours"])
        model.train(resume=True, data=DATA, save_dir=RUN_DIR, workers=CPUS, device=0)
    else:
        assert before == 0, f"{RUN_DIR} has results but no resume.pt: move the folder away to start over"
        if CFG["wide_width"]:
            cfg = wide_yaml(CFG["wide_width"], f"{RUNS}/wildfire-wide.yaml")
            start = sliced_init(cfg, CFG["wide_init"], f"{RUNS}/wide_init.pt") if CFG["wide_init"] else cfg
        else:
            start = CFG["model"]
        print(f"New run: {CFG['epochs']} epochs from {start}")
        model = YOLO(start)
        add_session_callbacks(model, RUN_DIR, CFG["job_limit_hours"], CFG["final_margin_hours"])
        model.train(data=DATA, epochs=CFG["epochs"], imgsz=CFG["imgsz"], batch=CFG["batch"], project=RUNS,
                    name=CFG["run_name"], exist_ok=True, plots=False, deterministic=False, seed=0, workers=CPUS,
                    device=0, **CFG["hyp"])
    done = epochs_done(RUN_DIR)
    status.update(epochs_before=before, epochs_done=done, progressed=done > before)
    res = pd.read_csv(f"{RUN_DIR}/results.csv")
    res.columns = [c.strip() for c in res.columns]
    if "time" in res.columns and len(res) > 1:
        per_epoch = res["time"].diff().iloc[1:].median() / 3600
        status["hours_per_epoch"] = round(per_epoch, 3)
        print(f"{done} of {CFG['epochs']} epochs; one epoch takes about {per_epoch:.2f} h; "
              f"{(CFG['epochs'] - done) * per_epoch:.1f} GPU hours left")

    best = f"{RUN_DIR}/weights/best.pt"
    if done >= CFG["epochs"] and os.path.exists(best):
        print("All epochs done: validating on all organizer validation images")
        row = evaluate(best, FULL, class_names(5), CFG["imgsz"], 32, device=0)
        json.dump({"weights": best, **{k: CFG[k] for k in ("imgsz", "epochs", "n_classes", "model", "wide_width", "hyp")}, **row},
                  open(f"{RUN_DIR}/final_metrics.json", "w"), indent=2)
        show(pd.DataFrame([row]), ["AP50-95 (3 scored)", "AP50 (3 scored)", "AP50-95 fire", "AP50-95 smoke", "AP50-95 ground vehicles"])
        json.dump({"finished": time.strftime("%Y-%m-%d %H:%M")}, open(finished_flag, "w"))
        status["finished"] = True
else:
    print("This run is already finished:", open(finished_flag).read())

json.dump(status, open(f"{RUNS}/{CFG['run_name']}_status.json", "w"))
print("status:", status)
