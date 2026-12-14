"""Attribute proxy-object misses to an observable stage at IoU 0.5."""

import json
import sys
from pathlib import Path
from score import iou

report = json.loads(Path(sys.argv[1]).read_text())
output = []
for row in report["examples"]:
    for cls, *box in row["truth"]:
        matches = [p for p in row["raw"] if iou(box, p) >= 0.5]
        correct = [p for p in matches if p[5] == cls]
        if any(p[5] == cls and iou(box, p) >= 0.5 for p in row["operating"]):
            stage = "operating match available"
        elif not matches:
            stage = "no localized post-NMS proposal"
        elif not correct:
            stage = "localized under another label"
        elif max(p[4] for p in correct) < (0.46, 0.22, 0.32)[cls]:
            stage = "correct proposal below threshold"
        else:
            stage = "downstream filtering or changed NMS candidate set"
        output.append(dict(path=row["path"], category=cls, box=box, stage=stage))
Path(sys.argv[2]).write_text(json.dumps(output, indent=2) + "\n")
