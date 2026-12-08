# Export test-set mask PR and F1 curves (guard, pore, macro) for the seed-42 YOLO models
# on a 0..1 grid with step 0.0025, matching the columns read by make_figures.py.
import contextlib, io, csv, numpy as np
from ultralytics import YOLO
BASE = "/home/rmedu-07/stomataAI/v2"
cfg = f"{BASE}/figures/_test.yaml"
grid = np.round(np.arange(0, 1.00001, 0.0025), 4)
for sub, tag in (("yolov8s", "yolov8"), ("yolo26s", "yolo26")):
    with contextlib.redirect_stdout(io.StringIO()):
        r = YOLO(f"{BASE}/runs/{sub}_640_s42/weights/best.pt").val(data=cfg, split="test", imgsz=640, batch=1,
              device=0, plots=True, verbose=False, project=f"{BASE}/figures", name=f"_prf1_{sub}", exist_ok=True)
    names = [r.names[i] for i in r.seg.ap_class_index]
    cur = {c[2] + "|" + c[3]: c for c in r.seg.curves_results}
    pr = next(c for k, c in cur.items() if k.startswith("Recall|Precision"))
    f1 = next(c for k, c in cur.items() if "F1" in k)
    for kind, c in (("pr", pr), ("f1", f1)):
        x, ys = np.asarray(c[0]), np.atleast_2d(c[1])
        cols = {n: np.interp(grid, x, y) for n, y in zip(names, ys)}
        with open(f"{BASE}/figures/fig_{kind}_{tag}_seed42.csv", "w", newline="") as fh:
            w = csv.writer(fh); w.writerow(["x", "guard", "pore", "macro"])
            for i, g in enumerate(grid):
                gu, po = cols["guard"][i], cols["pore"][i]
                w.writerow([g, round(gu, 4), round(po, 4), round((gu + po) / 2, 4)])
    print(tag, "AP50", {n: round(float(r.seg.ap50[i]), 3) for i, n in enumerate(names)}, "mAP50", round(float(r.seg.map50), 3))


# Confusion matrices (rows predicted, columns true; guard, pore, background; column-normalised)
# and AP@0.50 per class for Figs 5 and 6 of the manuscript.
import json
summary = {}
for sub, tag in (("yolov8s", "yolov8"), ("yolo26s", "yolo26")):
    with contextlib.redirect_stdout(io.StringIO()):
        r = YOLO(f"{BASE}/runs/{sub}_640_s42/weights/best.pt").val(data=cfg, split="test", imgsz=640, batch=1,
              device=0, plots=True, verbose=False, project=f"{BASE}/figures", name=f"_prf1_{sub}", exist_ok=True)
    m = np.array(r.confusion_matrix.matrix, dtype=float)
    keep = [1, 2, 3] if m.shape[0] == 4 else list(range(m.shape[0]))
    m = m[np.ix_(keep, keep)]
    colsum = m.sum(axis=0, keepdims=True)
    norm = np.divide(m, colsum, out=np.zeros_like(m), where=colsum > 0)
    names = [r.names[i] for i in r.seg.ap_class_index]
    summary[tag] = {"confusion_counts": m.tolist(), "confusion_colnorm": norm.round(4).tolist(),
                    "ap50": {n: float(r.seg.ap50[i]) for i, n in enumerate(names)},
                    "map50": float(r.seg.map50)}
json.dump(summary, open(f"{BASE}/figures/fig_val_summary_seed42.json", "w"), indent=1)
print(json.dumps(summary, indent=1))
