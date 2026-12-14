"""Repeat cold trials in fresh interpreters; first handler call includes lazy loading."""

import argparse
import base64
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

parser = argparse.ArgumentParser()
parser.add_argument("image", type=Path)
parser.add_argument("mode", choices=["single", "objects"])
parser.add_argument("--child", action="store_true")
args = parser.parse_args()
if args.child:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from api import DetectionRequest, detect_waste

    request = DetectionRequest(
        image=base64.b64encode(args.image.read_bytes()).decode(), mode=args.mode
    )
    times = []
    for _ in range(6):
        start = perf_counter()
        detect_waste(request)
        times.append((perf_counter() - start) * 1000)
    print(json.dumps(times))
else:
    import numpy as np

    runs = []
    for _ in range(5):
        output = subprocess.check_output(
            [sys.executable, __file__, str(args.image), args.mode, "--child"], text=True
        )
        runs.append(json.loads(output.splitlines()[-1]))
    values = np.array(runs)
    print(
        json.dumps(
            dict(
                image=args.image.name,
                mode=args.mode,
                asset_dir=os.getenv("ECOVISION_ASSET_DIR", "."),
                cold_p50_p95_ms=np.percentile(values[:, 0], [50, 95]).tolist(),
                warm_p50_p95_ms=np.percentile(values[:, 1:], [50, 95]).tolist(),
                samples_ms=runs,
            ),
            indent=2,
        )
    )
