"""Builds report/Wildfire_Report.pdf and the chart images used by the slides, from results.json.
    python make_report.py      (needs reportlab and matplotlib)"""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image, ListFlowable, ListItem, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(f"{HERE}/results.json"))
F = R["final"]
os.makedirs(f"{HERE}/figures", exist_ok=True)
INK, MUTED, ACCENT, GRID = "#1F2933", "#6B7280", "#C2410C", "#E5E7EB"
CLS = {"Fire": "#C2410C", "Smoke": "#64748B", "Ground vehicle": "#15803D"}


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


# ---- figure 1: INT8 mAP at each training stage
st = R["stages"]
fig, ax = plt.subplots(figsize=(7.2, 3.0), dpi=200)
x = range(len(st))
ax.bar([i - 0.18 for i in x], [s[1] for s in st], 0.36, color="#CBD5E1", label="FP32")
ax.bar([i + 0.18 for i in x], [s[2] for s in st], 0.36, color=ACCENT, label="submitted format (INT8; FP16 for the last)")
for i, s in enumerate(st):
    ax.text(i + 0.18, s[2] + 0.25, f"{s[2]:.2f}", ha="center", fontsize=9, color=INK)
ax.set_xticks(list(x))
ax.set_xticklabels([s[0] for s in st], fontsize=8, color=INK)
ax.set_ylim(30, 41.5)
ax.set_ylabel("mAP50-95 (3,000 val images)", fontsize=9, color=MUTED)
ax.legend(frameon=False, fontsize=8, loc="upper left")
style(ax)
fig.tight_layout()
fig.savefig(f"{HERE}/figures/stages.png")
plt.close(fig)

# ---- figure 2: inference input size, per class (model trained at 640)
size = {"640": (28.86, 38.03, 39.88), "800": (28.86, 34.43, 41.95), "960": (26.41, 26.75, 40.85)}
fig, ax = plt.subplots(figsize=(5.2, 2.8), dpi=200)
for k, (name, c) in enumerate(CLS.items()):
    ax.bar([i + (k - 1) * 0.26 for i in range(3)], [v[k] for v in size.values()], 0.26, color=c, label=name)
ax.set_xticks(range(3))
ax.set_xticklabels([f"{s} px" for s in size], color=INK)
ax.set_ylim(20, 45)
ax.set_ylabel("INT8 AP50-95", fontsize=9, color=MUTED)
ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center")
style(ax)
fig.tight_layout()
fig.savefig(f"{HERE}/figures/input_size.png")
plt.close(fig)

# ---- PDF
ss = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=ss["Title"], fontName="Helvetica-Bold", fontSize=18, textColor=colors.HexColor(INK),
                    alignment=0, spaceAfter=4)
SUB = ParagraphStyle("SUB", parent=ss["Normal"], fontSize=9.5, textColor=colors.HexColor(MUTED), spaceAfter=10)
H2 = ParagraphStyle("H2", parent=ss["Heading2"], fontName="Helvetica-Bold", fontSize=12.5,
                    textColor=colors.HexColor(ACCENT), spaceBefore=10, spaceAfter=4)
P = ParagraphStyle("P", parent=ss["Normal"], fontSize=9.3, leading=12.6, textColor=colors.HexColor(INK))
SM = ParagraphStyle("SM", parent=P, fontSize=8, leading=10, textColor=colors.HexColor(MUTED))
TC = ParagraphStyle("TC", parent=P, fontSize=8, leading=10)


def bullets(items):
    return ListFlowable([ListItem(Paragraph(t, P), leftIndent=10, value="•") for t in items], bulletType="bullet",
                        start="•", leftIndent=12, bulletFontSize=8)


def table(rows, widths, bold_last=False):
    data = [[Paragraph(str(c), TC) for c in r] for r in rows]
    t = Table(data, colWidths=widths, repeatRows=1)
    st = [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F3F4F6")),
          ("LINEBELOW", (0, 0), (-1, 0), 0.6, colors.HexColor("#9CA3AF")),
          ("LINEBELOW", (0, 1), (-1, -1), 0.3, colors.HexColor(GRID)),
          ("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 2.5),
          ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5)]
    if bold_last:
        st.append(("BACKGROUND", (0, -1), (-1, -1), colors.HexColor("#FFF1E6")))
    t.setStyle(TableStyle(st))
    return t


server = "; ".join(f"{n}: {s:.4f}" for n, s in R["server"])
doc = SimpleDocTemplate(f"{HERE}/Wildfire_Report.pdf", pagesize=letter, leftMargin=0.75 * inch, rightMargin=0.75 * inch,
                        topMargin=0.65 * inch, bottomMargin=0.65 * inch, title="Wildfire Detection Hackathon - Report",
                        author="Kaiyuan Lai, Maneesha")
s = [Paragraph("Wildfire Detection Hackathon: Short Report", H1),
     Paragraph("Kaiyuan Lai and Maneesha &middot; Northeastern University &times; Bayes Studio &middot; December 2026", SUB),
     Paragraph(f"<b>Result.</b> A YOLO11n detector (2.6 M parameters, ONNX with FP16 weights, {F['onnx_bytes'] / 1e6:.2f} MB) "
               f"reaches <b>{F['sub']:.2f} mAP50-95</b> on 3,000 held-out organizer validation images, scored like the "
               f"server, and <b>{F['server']:.4f} on the leaderboard</b> (public test set; earlier submissions: {server}). "
               "Strategy: keep the model small and spend the compute on <b>more distinct training images</b>, "
               "which gave every real gain; check each idea against a measured noise level before keeping it.", P),
     Paragraph("1. Data handling", H2),
     bullets([
         "<b>Organizer data only</b>: 655,534 images (595,905 train / 59,629 val), YOLO format, 5 classes. Trained on the 3 "
         "scored classes (fire, smoke, ground vehicle); aerial and sea vehicle boxes were dropped (background).",
         "<b>Moving the data</b>: converted on Colab (long side to 1280 px, or up to 2048 px for images with small boxes; "
         "a perceptual hash per image) and uploaded as 4 private Kaggle datasets (56.7 GB), then copied to the Explorer "
         "cluster. For training, images were pre-resized to 640 px (JPEG q90): reading full-size images was the bottleneck.",
         "<b>Validation</b>: a fixed random 3,000-image subset of the organizer val split (seed 0), never trained on. "
         "Every exported model is scored with the submission's own <i>predict.py</i> on the original-resolution images and "
         "pycocotools, like the server; this matched the starting kit's check_submission.py exactly.",
         "<b>Training subsets</b> are random and disjoint between stages (by file name): 20% of train (119k) on Kaggle, "
         "the 5% experiment subset (30k), 200k unseen images on the cluster, and finally 142k more unseen images "
         "(10 epochs on an H200) for the final model.",
         "<b>External data tested and removed</b>: D-Fire and FASDD (CV/UAV/RS). A perceptual-hash check found 60% / 56% / 25% / "
         "2% of them already in the organizer data; 71.6k images were new. They have no vehicle labels, so two variants "
         "were tested: drop images with vehicles, or add YOLO11x pseudo-labels. Neither helped (section 3).",
         "<b>Augmentation</b>: Ultralytics defaults (mosaic, HSV jitter, left-right flip 0.5, scale 0.5, translate 0.1), "
         "mosaic switched off for the last epoch(s). Fine-tuning stages: SGD, lr0 0.002 decaying linearly to 0.0002, no warm-up.",
     ]),
     Paragraph("2. What we tried", H2),
     Paragraph("Small-scale screening (YOLO11n, 640 px, 5% subset, 20 epochs, Ultralytics val mAP50-95). Seed noise: a repeat "
               "with only the training seed changed moved the score by 0.21 points, so a difference counts as real above "
               "1.0 point; within that, the simpler option is kept.", P), Spacer(1, 3),
     table([["Experiment", "mAP50-95", "Verdict"],
            ["A: 3 training classes", "33.41", "reference"],
            ["A, training seed 1 (noise check)", "33.62", "noise 0.21"],
            ["B: 5 training classes, 2 dropped at inference", "33.60", "no real difference: keep 3"],
            ["A + D-Fire/FASDD, YOLO11x vehicle pseudo-labels", "33.33", "no gain: no external data"],
            ["A + D-Fire/FASDD, images with vehicles dropped", "33.18", "no gain"],
            ["Wider YOLO11 (width 0.375, 5.46 M params, 5.98 MB INT8)", "-", "stopped after 1 epoch (time)"]],
           [3.6 * inch, 0.9 * inch, 2.4 * inch]), Spacer(1, 6),
     Paragraph("Full-scale runs and export choices (3,000 val images, server metric):", P), Spacer(1, 3),
     table([["Model / setting", "FP32", "INT8", "Note"],
            ["base: 5% subset, 20 ep (cluster)", "34.82", "34.08", "server 0.3748"],
            ["kaggle: 20% of train, 12 ep (Kaggle T4)", "37.27", "35.59", "server 0.3923"],
            ["kaggle, inference at 800 / 960 px", "36.34 / 33.95", "35.08 / 31.34", "worse"],
            ["kaggle, 800 calibration images instead of 300", "37.27", "35.70", "+0.11 (noise)"],
            ["kaggle, left-right flip at test time", "-", "35.78", "+0.19 (noise), 2x time"],
            ["kaggle, Percentile calibration", "-", "-", "out of memory (61 GB)"],
            ["kaggle re-trained on the 30k subset, 15 ep", "36.34*", "-", "peaked at ep 13"],
            ["kaggle06: + 15% unseen images, 12 ep (Kaggle)", "38.38", "37.20", ""],
            ["k_fresh: kaggle + 200k unseen, 5 ep, lr0 0.005", "38.85", "37.33", ""],
            ["kft2 / kft2b: kft_fresh + 100k unseen, 2 ep, lr0 0.002 / 0.001", "36.91 / 38.03", "36.39 / 36.99", "worse"],
            ["wide YOLO11 (5.46 M params, trained by Maneesha on Kaggle)", "38.37", "37.74", "+0.15 (noise); INT8 drop only 0.6"],
            ["kft_fresh: + 200k unseen, 5 ep, lr0 0.002", "38.90", "37.59", "INT8 submitted: server 0.4108"],
            [f"<b>kfthA: kft_fresh + 142k unseen, 10 ep, lr0 0.002, H200 (final)</b>", f"<b>{F['fp32']:.2f}</b>",
             f"{F['int8']:.2f}", f"<b>FP16 {F['sub']:.2f} submitted: server {F['server']:.4f}</b>"]],
           [3.25 * inch, 1.0 * inch, 1.0 * inch, 1.65 * inch], bold_last=True),
     Paragraph("* Ultralytics validation metric on the same 3,000 images (not exported). NMS IoU sweep on base: "
               "0.5 / 0.6 / 0.7 / 0.8 gave 33.77 / 34.03 / 34.08 / 33.65, so 0.7 is used (conf 0.001, top 100 boxes).", SM),
     Paragraph("3. What worked, what did not, and why", H2),
     Image(f"{HERE}/figures/stages.png", width=6.6 * inch, height=2.75 * inch),
     Paragraph("<b>Worked</b>", P),
     bullets([
         "<b>More distinct images</b> was the only lever that moved the score by more than the noise: 5% to 20% of train "
         "gave +1.5 INT8 (34.08 to 35.59; server 0.3748 to 0.3923); fine-tuning on unseen images added +1.6 (Kaggle, 15%) "
         "and +2.0 (cluster, 200k) on top. The organizer data mixes many sources, so new images add new scenes.",
         f"<b>A long enough fine-tune, then FP16 instead of INT8</b> (server 0.4108 to {F['server']:.4f}): 10 epochs on "
         "142k unseen images let the learning rate anneal (+0.75 on validation, Ultralytics metric), and FP16 weights "
         f"({F['onnx_bytes'] / 1e6:.2f} MB, under the limit) avoid the INT8 drop ({F['fp32']:.2f} FP32 vs {F['int8']:.2f} INT8). "
         "With an H200 an epoch took about 3 minutes instead of about 25 on a P100.",
         "<b>Fine-tuning recipe</b>: SGD with a small learning rate (0.002) and no warm-up, starting from the trained "
         "weights. lr0 0.005 from the same start was a little worse (37.33).",
         "<b>Export</b>: the constant box-decoding grid is cut from the ONNX graph (done in predict.py; saves about 0.4 MB "
         "at 960 px). Static INT8 (QDQ, per-channel, S8S8). The last layer of each head branch keeps float activations "
         "with INT8 weights: every weight is INT8 (100% on the server's check) while boxes and scores keep full resolution. "
         "Unsigned activations (U8S8) increased the error against FP32 by a third on AVX2 CPUs without VNNI.",
     ]),
     Paragraph("<b>Did not work</b>", P),
     bullets([
         "<b>Short extra fine-tunes</b>: 2 more epochs on 100k unseen images lowered FP32 by 0.9 (lr0 0.001) and 2.0 "
         "(lr0 0.002). Each fine-tune restarts at a high learning rate with fresh optimizer momentum, and 2 epochs are too "
         "few to anneal again; the larger learning rate lost more. Re-run from the final model on the same 142k images "
         "for 10 epochs (H200, about 3 minutes per epoch), validation rose to 38.78 / 38.74 (lr0 0.002 / 0.001) against "
         "38.03 for kft_fresh (Ultralytics metric, same 3,000 images): +0.75, confirming the cause. That run is the final "
         "model.",
         "<b>External data</b>: most of it duplicates the organizer data, the rest comes from other domains, and "
         "pseudo-labelled vehicles are noisy; the hidden test set is closest to the organizer data.",
         "<b>Larger input at inference</b> (chart below): the model was trained at 640 px. Upscaling helps small vehicles "
         "at 800 px (39.9 to 42.0) but breaks large, diffuse smoke (38.0 to 34.4, 26.8 at 960 px).",
         "<b>Test-time flip and more calibration images</b>: within the noise (+0.19, +0.11); the flip doubles CPU time.",
         "<b>More epochs on the same images</b>: re-training on the 30k subset peaked at epoch 13 and then declined.",
         "<b>Training on raw images on the cluster</b>: the shared file system served about 10-40 files/s at night, "
         "so the label scan alone took hours, the GPU sat idle and the job was cancelled. Pre-resized subsets with labels "
         "scanned on CPU fixed it. Ultralytics' <i>fraction</i> takes the first N sorted files (whole sources missing), "
         "so random file lists are used instead.",
     ]),
     Image(f"{HERE}/figures/input_size.png", width=4.6 * inch, height=2.48 * inch),
     Paragraph("4. Final model", H2),
     table([["Item", "Value"],
            ["Architecture", "YOLO11n (Ultralytics), COCO-pretrained, 3 classes, 640 x 640 letterbox input"],
            ["Training", "20% of train, 12 ep (Kaggle) -> 30k subset, 15 ep -> 200k unseen, 5 ep (P100) -> "
                         "142k unseen, 10 ep (H200)"],
            ["Parameters", f"{F['params']:,} (fused)"],
            ["ONNX file", f"{F['onnx_bytes']:,} bytes, FP16 weights, float32 inputs/outputs (submission total "
                          f"{F['submission_bytes']:,} bytes, limit 6,291,456)"],
            ["mAP50-95, 3,000 val images", f"FP16 {F['sub']:.2f} (FP32 {F['fp32']:.2f}; INT8 would give {F['int8']:.2f})"],
            ["Leaderboard", f"{F['server']:.4f} (public test set)"],
            ["FP16 per class (AP50-95)", f"fire {F['fire']:.2f}, smoke {F['smoke']:.2f}, ground vehicle {F['vehicle']:.2f}"],
            ["Speed", f"{F['ms']} ms per image on 2 CPU threads (cluster CPU)"],
            ["Post-processing", "per-class NMS IoU 0.7, conf 0.001, top 100 detections"]],
           [1.9 * inch, 5.0 * inch]),
     Paragraph("5. What we would try next", H2),
     bullets([
         "One continuous run on the full training set. Our stages added up to about 3.1 M image views (about 5 full "
        "epochs), with short, low learning-rate fine-tunes after the first stage. A single run on all 596k images with "
        "one cosine schedule for 20-30 epochs (35-50 GPU hours on a P100) should do better; we expect a few points, "
        "but we have not tested it. Staging was the right choice for our compute budget: at equal compute, new images "
        "gave more than repeated ones.",
         "A bigger model: FP16 YOLO11n already uses most of the 6 MB, so a wider model needs INT8. The wide YOLO11 "
         "(5.46 M parameters, 5.6 MB INT8) lost only 0.6 points to INT8 (nano: 1.3), so with more training it should win; "
         "quantization-aware training could shrink the INT8 drop further.",
         "Try YOLO26n: NMS-free and built for CPU and INT8 deployment; our export and INT8 pipeline were built around "
         "YOLO11, so switching was not possible within the hackathon.",
         "Multi-scale training (helps small, distant vehicles without hurting smoke) and per-source error analysis "
         "(fog, sunset, night) to target hard cases.",
         "Distillation from a large teacher (e.g. YOLO11x fine-tuned on this data).",
     ]),
     Paragraph("6. Code", H2),
     Paragraph("GitHub: <b>https://github.com/BernieLai2001/wildfire-yolo-hackathon</b>. Training (Kaggle notebooks 05-06 and the cluster scripts in hpc/), "
               "ONNX INT8 and FP16 export (hpc/export.py, hpc/fp16_export.py), inference (submission/predict.py) and a README with the steps to "
               "reproduce the final model. The dataset is not included.", P)]
doc.build(s)
print("written", f"{HERE}/Wildfire_Report.pdf")
