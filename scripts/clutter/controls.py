"""Generate repeatable no-waste patterns and time the single-mode API handler locally."""

import base64
import json
from pathlib import Path
import sys
from time import perf_counter
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from api import DetectionRequest, detect_waste

rows = []
y, x = np.indices((240, 320))
for name, gray in (
    ("flat", x * 0 + 128),
    ("gradient", x * 255 // 319),
    ("checker", (x // 12 + y // 12) % 2 * 255),
    ("stripes", x // 6 % 2 * 255),
    ("noise", np.random.default_rng(143).integers(0, 256, x.shape)),
):
    image = cv2.cvtColor(gray.astype("uint8"), cv2.COLOR_GRAY2BGR)
    request = DetectionRequest(
        mode="single", image=base64.b64encode(cv2.imencode(".jpg", image)[1]).decode()
    )
    times = []
    for _ in range(12):
        start = perf_counter()
        result = detect_waste(request)
        times.append((perf_counter() - start) * 1000)
    rows.append(
        dict(
            control=name,
            estimate=result["frame_estimate"],
            first_ms=times[0],
            warm_p50_p95_ms=np.percentile(times[1:], [50, 95]).tolist(),
        )
    )
Path(sys.argv[1]).write_text(json.dumps(rows, indent=2) + "\n")
