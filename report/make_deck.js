// Builds report/Wildfire_Presentation.pptx from results.json (and demo images in report/demo/, if present).
//   NODE_PATH=<folder with node_modules> node make_deck.js
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");

const HERE = __dirname;
const R = JSON.parse(fs.readFileSync(path.join(HERE, "results.json"), "utf8"));
const F = R.final;
const THEME = {
  name: "Ember",
  headFontFace: "Calibri",
  bodyFontFace: "Calibri",
  colors: { dk1: "1F2933", lt1: "FFFFFF", dk2: "2A2F36", lt2: "F3F4F6", accent1: "C2410C", accent2: "64748B",
            accent3: "15803D", accent4: "F59E0B", accent5: "CBD5E1", accent6: "7C2D12", hlink: "C2410C", folHlink: "7C2D12" },
};
const HEX = { ink: "1F2933", muted: "6B7280", ember: "C2410C", smoke: "64748B", veh: "15803D", grid: "E5E7EB",
              light: "F3F4F6", pale: "CBD5E1", dark: "2A2F36", white: "FFFFFF", amber: "F59E0B" };

const pres = new pptxgen();
pres.layout = "LAYOUT_16x9"; // 10 x 5.625 in
pres.title = "Wildfire Detection Hackathon";
pres.author = "Kaiyuan Lai";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;

pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: HEX.white },
  objects: [{ text: { text: "Wildfire Detection Hackathon  |  Kaiyuan Lai",
                      options: { x: 0.5, y: 5.25, w: 6, h: 0.25, fontSize: 9, color: HEX.muted, isTextBox: true } } }],
  slideNumber: { x: 9.0, y: 5.25, w: 0.5, h: 0.25, fontSize: 9, color: HEX.muted, align: "right" },
  placeholders: [],
});
pres.defineSlideMaster({ title: "DARK", background: { color: HEX.dark }, objects: [] });

function title(slide, text, sub) {
  slide.addText(text, { x: 0.5, y: 0.3, w: 9, h: 0.6, fontSize: 28, bold: true, color: HEX.ink, margin: 0, isTextBox: true,
                        objectName: "Title" });
  if (sub) slide.addText(sub, { x: 0.5, y: 0.88, w: 9, h: 0.35, fontSize: 13, color: HEX.muted, margin: 0, isTextBox: true,
                                objectName: "Subtitle" });
}
function card(slide, x, y, w, h, fill) {
  slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y, w, h, rectRadius: 0.08, fill: { color: fill || HEX.light },
                                                  line: { color: fill || HEX.light } });
}
function stat(slide, x, y, w, value, label, color) {
  slide.addText(value, { x, y, w, h: 0.75, fontSize: 40, bold: true, color: color || HEX.ember, margin: 0, isTextBox: true });
  slide.addText(label, { x, y: y + 0.75, w, h: 0.5, fontSize: 12, color: HEX.muted, margin: 0, valign: "top", isTextBox: true });
}
function bullets(slide, items, opt) {
  const runs = items.map((t, i) => {
    const parts = Array.isArray(t) ? t : [t];
    return parts.map((p, j) => ({
      text: typeof p === "string" ? p : p.text,
      options: { ...(typeof p === "string" ? {} : p.options), bullet: j === 0 ? true : undefined,
                 breakLine: j === parts.length - 1 && i < items.length - 1 ? true : undefined },
    }));
  }).flat();
  slide.addText(runs, { fontSize: 14, color: HEX.ink, valign: "top", paraSpaceAfter: 6, isTextBox: true, ...opt });
}
const chartText = { catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt",
                    legendFontFace: "+mn-lt", titleFontFace: "+mn-lt" };

// ---------- 0. Cover
pres.addSection({ title: "Overview" });
let s = pres.addSlide({ masterName: "DARK", sectionTitle: "Overview" });
s.addText("Wildfire Detection Hackathon", { x: 0.6, y: 1.3, w: 8.8, h: 0.8, fontSize: 40, bold: true, color: HEX.white,
                                            margin: 0, isTextBox: true });
s.addText("A 3 MB INT8 YOLO detector for fire, smoke and ground vehicles", { x: 0.6, y: 2.1, w: 8.8, h: 0.5, fontSize: 18,
                                            color: HEX.pale, margin: 0, isTextBox: true });
s.addText([{ text: F.server.toFixed(4), options: { fontSize: 44, bold: true, color: HEX.amber } },
           { text: "   leaderboard mAP50-95 (public test set)", options: { fontSize: 16, color: HEX.pale } }],
          { x: 0.6, y: 3.2, w: 8.8, h: 0.8, margin: 0, isTextBox: true });
s.addText("Kaiyuan Lai  ·  Northeastern University × Bayes Studio  ·  December 2026",
          { x: 0.6, y: 4.7, w: 8.8, h: 0.35, fontSize: 12, color: HEX.pale, margin: 0, isTextBox: true });

// ---------- 1. Approach
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Overview" });
title(s, "Our approach in one slide", "Keep the model small; spend the compute on more distinct training images");
const cols = [
  ["Problem", "Detect fire, smoke and ground vehicles. Ranked by COCO mAP50-95 on a hidden test set; all files < 6.29 MB; CPU inference."],
  ["Strategy", "YOLO11n as ONNX with INT8 weights. Every training stage adds images the model has never seen. Each idea is kept only if it beats the measured noise (1 point)."],
  ["Checking", "3,000 held-out validation images, scored with our own predict.py and pycocotools, exactly as the server does."],
];
cols.forEach(([h, t], i) => {
  const x = 0.5 + i * 3.05;
  card(s, x, 1.45, 2.85, 2.0);
  s.addText(h, { x: x + 0.2, y: 1.58, w: 2.45, h: 0.35, fontSize: 16, bold: true, color: HEX.ember, margin: 0, isTextBox: true });
  s.addText(t, { x: x + 0.2, y: 1.95, w: 2.45, h: 1.4, fontSize: 12, color: HEX.ink, margin: 0, valign: "top", isTextBox: true });
});
stat(s, 0.5, 3.7, 2.85, F.int8.toFixed(2), "INT8 mAP50-95 on validation (FP32 " + F.fp32.toFixed(2) + ")");
stat(s, 3.55, 3.7, 2.85, F.server.toFixed(4), "leaderboard (from 0.3748 at the first submission)");
stat(s, 6.6, 3.7, 2.85, (F.submission_bytes / 1e6).toFixed(2) + " MB", "whole submission, 100% INT8 weights");

// ---------- 2. Data handling
pres.addSection({ title: "Method" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Method" });
title(s, "Data handling", "Organizer data only, in disjoint random subsets that grow with each stage");
bullets(s, [
  [{ text: "655,534 images ", options: { bold: true } }, "(595,905 train / 59,629 val), YOLO format; trained on the 3 scored classes"],
  [{ text: "Pre-resized to 640 px ", options: { bold: true } }, "for training: reading full-size images from shared storage was the bottleneck"],
  [{ text: "Validation: ", options: { bold: true } }, "a fixed random 3,000 val images, never trained on, at original resolution"],
  [{ text: "External data removed: ", options: { bold: true } }, "D-Fire / FASDD were 25-60% duplicates and gave no gain"],
  [{ text: "Augmentation: ", options: { bold: true } }, "Ultralytics defaults (mosaic, HSV, flip, scale); fine-tunes use SGD lr 0.002, no warm-up"],
], { x: 0.5, y: 1.4, w: 4.6, h: 3.7, fontSize: 13 });
const subsets = [["20% of train", "119k images", "Kaggle, 12 ep"], ["Experiment subset", "30k images", "cluster, 15 ep"],
                 ["Unseen round 1", "200k images", "cluster, 5 ep"], ["Unseen round 2", "100k images", "cluster, 2 ep"]];
s.addText("Training images per stage (no image used twice)", { x: 5.4, y: 1.4, w: 4.1, h: 0.3, fontSize: 12, bold: true,
                                                               color: HEX.muted, margin: 0, isTextBox: true });
subsets.forEach(([a, b, c], i) => {
  const y = 1.8 + i * 0.82;
  card(s, 5.4, y, 4.1, 0.68, i === 2 ? "FFEDD5" : HEX.light);
  s.addText(a, { x: 5.6, y: y + 0.08, w: 1.9, h: 0.25, fontSize: 13, bold: true, color: HEX.ink, margin: 0, isTextBox: true });
  s.addText(c, { x: 5.6, y: y + 0.36, w: 1.9, h: 0.25, fontSize: 11, color: HEX.muted, margin: 0, isTextBox: true });
  s.addText(b, { x: 7.5, y: y + 0.12, w: 1.85, h: 0.45, fontSize: 18, bold: true, color: HEX.ember, align: "right", margin: 0,
                 isTextBox: true });
});

// ---------- 3. What we tried
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Method" });
title(s, "What we tried", "mAP50-95 on 3,000 validation images; differences below 1 point are noise");
const H = (t) => ({ text: t, options: { bold: true, color: HEX.white, fill: { color: HEX.dark } } });
const rows = [
  [H("Experiment"), H("Scale"), H("mAP50-95"), H("Verdict")],
  ["3 vs 5 training classes", "5%, 20 ep", "33.41 / 33.60", "same: keep 3"],
  ["Seed repeat (noise check)", "5%, 20 ep", "33.62", "noise 0.21"],
  ["+ D-Fire/FASDD, vehicle pseudo-labels", "5%, 20 ep", "33.33", "no gain"],
  ["+ D-Fire/FASDD, vehicle images dropped", "5%, 20 ep", "33.18", "no gain"],
  ["More data: 20% of train", "12 ep", "INT8 35.59", "+1.5"],
  ["Inference at 800 / 960 px", "INT8", "35.08 / 31.34", "worse"],
  ["Flip at test time / 800 calibration images", "INT8", "35.78 / 35.70", "noise"],
  ["Fine-tune on 15% / 200k unseen images", "INT8", "37.20 / 37.59", "+1.6 / +2.0"],
];
s.addTable(rows, { x: 0.5, y: 1.4, w: 9.0, colW: [3.6, 1.5, 1.9, 2.0], fontSize: 12, color: HEX.ink, rowH: 0.36,
                   border: { type: "solid", pt: 0.5, color: HEX.grid }, fill: { color: HEX.white }, valign: "middle" });

// ---------- 4. What worked
pres.addSection({ title: "Results" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
title(s, "What worked: more distinct images", "Each stage adds images the model has never seen");
s.addChart(pres.charts.BAR, [
  { name: "FP32", labels: R.stages.map((x) => x[0].replace("\n", " ")), values: R.stages.map((x) => x[1]) },
  { name: "INT8", labels: R.stages.map((x) => x[0].replace("\n", " ")), values: R.stages.map((x) => x[2]) },
], { x: 0.4, y: 1.35, w: 6.2, h: 3.75, barDir: "col", barGapWidthPct: 60, chartColors: [HEX.pale, HEX.ember],
     valAxisMinVal: 30, valAxisMaxVal: 40, valAxisMajorUnit: 2, showValue: true, dataLabelPosition: "outEnd",
     dataLabelFormatCode: "0.00", dataLabelFontSize: 10, dataLabelColor: HEX.ink, catAxisLabelFontSize: 10,
     valAxisLabelFontSize: 10, catAxisLabelColor: HEX.ink, valAxisLabelColor: HEX.muted,
     valGridLine: { color: HEX.grid, size: 0.5 }, catGridLine: { style: "none" }, showLegend: true, legendPos: "t",
     legendFontSize: 10, ...chartText });
stat(s, 6.9, 1.45, 2.6, "+3.5", "INT8 points from the first model (34.08) to the final one (37.59)");
stat(s, 6.9, 2.75, 2.6, "+0.036", "on the leaderboard: 0.3748 → 0.3923 → 0.4108");
s.addText("Also kept: NMS IoU 0.7 (best of 0.5-0.8), weight-only INT8 head, signed INT8 activations",
          { x: 6.9, y: 4.05, w: 2.6, h: 1.0, fontSize: 11, color: HEX.muted, margin: 0, valign: "top", isTextBox: true });

// ---------- 5. What did not work
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
title(s, "What did not work, and why");
const fails = [
  ["External data", "33.33 / 33.18 vs 33.41", "25-60% duplicates; the rest is another domain, and pseudo-labelled vehicles are noisy"],
  ["Larger input at inference", "35.08 at 800, 31.34 at 960", "Trained at 640: small vehicles gain (+2.1) but large, diffuse smoke falls (−3.6 / −11.3)"],
  ["Flip TTA, more calibration", "+0.19 / +0.11", "Within the noise; the flip also doubles CPU time"],
  ["Raw images on the cluster", "job cancelled", "Shared storage served ~10-40 files/s; the label scan took hours and the GPU sat idle"],
];
fails.forEach(([h, n, t], i) => {
  const x = 0.5 + (i % 2) * 4.6, y = 1.2 + Math.floor(i / 2) * 2.0;
  card(s, x, y, 4.4, 1.8);
  s.addText(h, { x: x + 0.2, y: y + 0.12, w: 4.0, h: 0.35, fontSize: 16, bold: true, color: HEX.ink, margin: 0, isTextBox: true });
  s.addText(n, { x: x + 0.2, y: y + 0.5, w: 4.0, h: 0.35, fontSize: 15, bold: true, color: HEX.ember, margin: 0, isTextBox: true });
  s.addText(t, { x: x + 0.2, y: y + 0.9, w: 4.0, h: 0.8, fontSize: 12, color: HEX.ink, margin: 0, valign: "top", isTextBox: true });
});

// ---------- 6. Final model
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Results" });
title(s, "Our final model", "YOLO11n, 3 classes, 640 × 640 input, ONNX with INT8 weights");
const spec = [["Parameters", F.params.toLocaleString("en-US")], ["ONNX file", F.onnx_bytes.toLocaleString("en-US") + " bytes"],
              ["Before INT8", F.fp32.toFixed(2) + " mAP50-95"], ["After INT8", F.int8.toFixed(2) + " mAP50-95"],
              ["Speed", F.ms + " ms / image, 2 CPU threads"], ["Leaderboard", F.server.toFixed(4)]];
spec.forEach(([k, v], i) => {
  const y = 1.45 + i * 0.6;
  s.addText(k, { x: 0.5, y, w: 1.7, h: 0.45, fontSize: 13, color: HEX.muted, margin: 0, valign: "middle", isTextBox: true });
  s.addText(v, { x: 2.2, y, w: 2.6, h: 0.45, fontSize: 17, bold: true, color: i === 3 || i === 5 ? HEX.ember : HEX.ink,
                 margin: 0, valign: "middle", isTextBox: true });
});
s.addChart(pres.charts.BAR, [{ name: "INT8 AP50-95", labels: ["Fire", "Smoke", "Ground vehicle"],
                               values: [F.fire, F.smoke, F.vehicle] }],
  { x: 5.2, y: 1.35, w: 4.3, h: 3.7, barDir: "col", barGapWidthPct: 50, chartColors: [HEX.ember, HEX.smoke, HEX.veh],
    valAxisMinVal: 0, valAxisMaxVal: 50, valAxisMajorUnit: 10, showValue: true, dataLabelPosition: "outEnd",
    dataLabelFormatCode: "0.0", dataLabelFontSize: 11, dataLabelColor: HEX.ink, catAxisLabelFontSize: 11,
    valAxisLabelFontSize: 10, catAxisLabelColor: HEX.ink, valAxisLabelColor: HEX.muted,
    valGridLine: { color: HEX.grid, size: 0.5 }, catGridLine: { style: "none" }, showLegend: false,
    showTitle: true, title: "INT8 AP50-95 per class", titleFontSize: 12, titleColor: HEX.muted, ...chartText });

// ---------- 7. Demo
pres.addSection({ title: "Demo" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Demo" });
title(s, "Demo: images the model never saw", "Organizer validation split (held out). Coloured: model, score ≥ 0.30. Thin white: ground truth");
const demoDir = path.join(HERE, "demo");
const picks = fs.existsSync(path.join(demoDir, "picks.json")) ? JSON.parse(fs.readFileSync(path.join(demoDir, "picks.json"), "utf8")) : [];
if (picks.length) {
  picks.slice(0, 4).forEach((p, i) => {
    const x = 0.5 + (i % 2) * 4.6, y = 1.35 + Math.floor(i / 2) * 1.95;
    s.addImage({ path: path.join(demoDir, p.file), x, y, w: p.w, h: 1.55, objectName: "Demo " + (i + 1) });
    s.addText(p.caption, { x, y: y + 1.57, w: 4.4, h: 0.3, fontSize: 11, color: p.mistake ? HEX.ember : HEX.ink, margin: 0,
                           isTextBox: true });
  });
} else {
  card(s, 0.5, 1.4, 9.0, 3.6);
  s.addText("Demo images go here (report/demo/picks.json)", { x: 0.5, y: 2.9, w: 9, h: 0.5, fontSize: 16, color: HEX.muted,
                                                              align: "center", isTextBox: true });
}

// ---------- 8. Next
s = pres.addSlide({ masterName: "DARK", sectionTitle: "Demo" });
s.addText("What we would try next", { x: 0.6, y: 0.4, w: 8.8, h: 0.6, fontSize: 28, bold: true, color: HEX.white, margin: 0,
                                       isTextBox: true });
const next = [["More data", "Use the ~150k training images still unused, and train longer"],
              ["Bigger model", "A wider YOLO11 (5.46 M params) still fits 6 MB as INT8"],
              ["Smaller INT8 drop", "Recover ~1.3 points: better calibration or quantization-aware training"],
              ["Small objects", "Multi-scale training for distant vehicles, without hurting smoke"],
              ["Hard cases", "Per-source error analysis: fog, sunset, night; distillation from YOLO11x"]];
next.forEach(([h, t], i) => {
  const y = 1.25 + i * 0.78;
  s.addShape(pres.shapes.OVAL, { x: 0.6, y: y + 0.05, w: 0.45, h: 0.45, fill: { color: HEX.ember }, line: { color: HEX.ember } });
  s.addText(String(i + 1), { x: 0.6, y: y + 0.05, w: 0.45, h: 0.45, fontSize: 14, bold: true, color: HEX.white, align: "center",
                             valign: "middle", margin: 0, isTextBox: true });
  s.addText(h, { x: 1.3, y, w: 2.4, h: 0.55, fontSize: 16, bold: true, color: HEX.white, valign: "middle", margin: 0, isTextBox: true });
  s.addText(t, { x: 3.7, y, w: 5.8, h: 0.55, fontSize: 14, color: HEX.pale, valign: "middle", margin: 0, isTextBox: true });
});

s.addText("Code: github.com/BernieLai2001/wildfire-yolo-hackathon", { x: 0.6, y: 5.1, w: 8.8, h: 0.3, fontSize: 12,
          color: HEX.amber, margin: 0, isTextBox: true, hyperlink: { url: "https://github.com/BernieLai2001/wildfire-yolo-hackathon" } });

(async () => {
  const out = path.join(HERE, "Wildfire_Presentation.pptx");
  await pres.writeFile({ fileName: out });
  const { applyTheme } = require(process.env.APPLY_THEME);
  await applyTheme(out, THEME);
  console.log("written", out);
})();
