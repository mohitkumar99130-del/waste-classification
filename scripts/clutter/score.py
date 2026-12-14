"""Score held-out development days. Never opens the reserved images."""

import argparse
import json
import sys
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import cv2
import numpy as np
import torch
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from decision import GROUPS, object_results


def iou(a, b):
    inter = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0, min(a[3], b[3]) - max(a[1], b[1])
    )
    area = lambda v: (v[2] - v[0]) * (v[3] - v[1])
    return inter / max(1e-9, area(a) + area(b) - inter)


def metric(rows, cls, threshold, operating):
    truth = [[b[1:] for b in r["truth"] if b[0] == cls] for r in rows]
    total = sum(map(len, truth))
    found = [set() for _ in rows]
    key = "operating" if operating else "raw"
    ranked = sorted(
        ((b[4], i, b[:4]) for i, r in enumerate(rows) for b in r[key] if b[5] == cls),
        reverse=True,
    )
    hits = []
    for _, i, box in ranked:
        overlap, j = max(
            ((iou(box, obj), j) for j, obj in enumerate(truth[i]) if j not in found[i]),
            default=(0, -1),
        )
        hits.append(overlap >= threshold)
        if hits[-1]:
            found[i].add(j)
    tp = sum(hits)
    precision = tp / len(hits) if hits else 0
    recall = tp / total if total else None
    if not total:
        return None, dict(
            gt=0, tp=0, fp=len(hits), precision=None, recall=None, f1=None
        )
    cum = np.cumsum(hits)
    p = cum / np.arange(1, len(hits) + 1)
    ap = np.mean([max(p[cum / total >= r], default=0) for r in np.linspace(0, 1, 101)])
    return float(ap), dict(
        gt=total,
        tp=tp,
        fp=len(hits) - tp,
        precision=precision,
        recall=recall,
        f1=2 * tp / (total + len(hits)),
    )


def run(path, data, out):
    start = perf_counter()
    model = YOLO(str(path))
    assert tuple(model.names.values()) == GROUPS
    rows = []
    timings = []
    cold = None
    for rec in json.loads((data / "manifest.json").read_text()):
        if rec["split"] != "val" or "excluded" in rec:
            continue
        frame = cv2.imread(str(data / "images/val" / (Path(rec["path"]).stem + ".jpg")))
        h, w = frame.shape[:2]
        truth = [
            [c, (x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h]
            for c, x, y, bw, bh in rec["proxy_boxes"]
        ]

        def predict(conf):
            return model.predict(
                frame,
                conf=conf,
                imgsz=512,
                device="cpu",
                max_det=60,
                agnostic_nms=True,
                verbose=False,
            )[0].boxes.data.tolist()

        thresholds = (0.46, 0.22, 0.32)
        t = perf_counter()
        served = object_results(predict(min(thresholds)), w, h, thresholds)
        elapsed = (perf_counter() - t) * 1000
        if cold is None:
            cold = (perf_counter() - start) * 1000
        else:
            timings.append(elapsed)
        raw = predict(0.001)
        op = [
            [*x["box"], x["confidence"], GROUPS.index(x["category"])]
            for x in served["items"]
        ]
        rows.append(
            dict(
                path=rec["path"],
                width=w,
                height=h,
                truth=truth,
                raw=raw,
                operating=op,
                mixed=served["mixed_waste"],
                expected=len({b[0] for b in truth}) == 2,
            )
        )
    counts = {k: 0 for k in ("tp", "fp", "tn", "fn")}
    for r in rows:
        counts[
            ("t" if r["mixed"] == r["expected"] else "f") + ("p" if r["mixed"] else "n")
        ] += 1
    metrics = {}
    for cls, label in enumerate(GROUPS):
        aps = [metric(rows, cls, t, False)[0] for t in np.linspace(0.5, 0.95, 10)]
        metrics[label] = dict(
            ap50=aps[0],
            ap5095=float(np.mean(aps)) if aps[0] is not None else None,
            **metric(rows, cls, 0.5, True)[1],
        )
    report = dict(
        model=str(path.name),
        sha256=sha256(path.read_bytes()).hexdigest(),
        bytes=path.stat().st_size,
        params=sum(p.numel() for p in model.model.parameters()),
        mixed=counts,
        classes=metrics,
        first_load_and_predict_ms=cold,
        warm_inference_decision_ms=np.percentile(timings, [50, 95]).tolist(),
        examples=rows,
    )
    out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("weights", "data", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args.weights, args.data, args.out)
