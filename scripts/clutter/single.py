"""Matched JPEG80 single-item regression on an ID-stable sample of TrashNet."""

import base64
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter
import zipfile
import cv2
import matplotlib
import numpy as np

root, archive, output = map(Path, sys.argv[1:])
sys.path.insert(0, str(root.resolve()))
from api import DetectionRequest, detect_waste
from decision import BIO, NONBIO

rows = []


def measure(name, raw, truth):
    frame = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    data = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
    req = DetectionRequest(image=base64.b64encode(data).decode(), mode="single")
    start = perf_counter()
    result = detect_waste(req)
    rows.append(
        dict(
            id=name,
            sha256=sha256(data).hexdigest(),
            truth=truth,
            prediction=result["frame_estimate"],
            handler_ms=(perf_counter() - start) * 1000,
        )
    )


with zipfile.ZipFile(archive) as z:
    selections = []
    for folder, group in (
        ("cardboard", BIO),
        ("paper", BIO),
        ("metal", NONBIO),
        ("glass", NONBIO),
        ("plastic", NONBIO),
        ("trash", "ambiguous"),
    ):
        names = [
            n
            for n in z.namelist()
            if n.startswith("dataset-resized/" + folder + "/") and n.endswith(".jpg")
        ]
        assert len(names) >= 16
        selections.extend(
            (n, group)
            for n in sorted(names, key=lambda n: sha256(n.encode()).digest())[:16]
        )
    for n, group in sorted(
        selections, key=lambda pair: sha256(pair[0].encode()).digest()
    ):
        measure(n, z.read(n), group)
for name in ("grace_hopper.jpg", "Minduka_Present_Blue_Pack.png", "logo2.png"):
    measure(
        name,
        (Path(matplotlib.get_data_path()) / "sample_data" / name).read_bytes(),
        "non-waste",
    )
output.write_text(json.dumps(rows, indent=2) + "\n")
