"""Measure raw pixel discrimination separately from operating-rule filtering."""

from collections import Counter
import json
from pathlib import Path
import sys
import cv2
import numpy as np
import torch
from .model import MaskDetector, resize
from .train import material, read
from .evaluate import OUT


@torch.inference_mode()
def diagnose(data):
    torch.set_num_threads(1)
    model = MaskDetector(OUT / "material.pt", 768).model
    report = {}
    for split in ("train", "val", "extra"):
        matrix = np.zeros((3, 3), np.int64)
        counts = Counter()
        for r in json.loads((OUT / "split.json").read_text()):
            if r["split"] != split or "duplicate_of" in r:
                continue
            frame = read(data, r, "images")
            frame = cv2.imdecode(
                cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])[1],
                cv2.IMREAD_COLOR,
            )
            raw = read(data, r, "masks")
            truth = material(raw)
            scores = (
                model(
                    torch.from_numpy(frame.transpose(2, 0, 1).copy())
                    .float()
                    .unsqueeze(0)
                    / 255
                )
                .softmax(1)[0]
                .numpy()
            )
            pred = scores.argmax(0)
            matrix += np.bincount((3 * truth + pred).ravel(), minlength=9).reshape(3, 3)
            for ci in (1, 2):
                mask = truth == ci
                counts[f"class_{ci}_correct_above_pixel_cutoff"] += int(
                    np.sum(mask & (pred == ci) & (scores[ci] >= 0.75))
                )
        report[split] = dict(pixel_confusion_truth_rows=matrix.tolist(), counts=counts)
    (OUT / "pixel-audit.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    diagnose(Path(sys.argv[1]))
