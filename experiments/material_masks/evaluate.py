"""Matched loopback HTTP benchmark and label-grounded evidence audit."""

import argparse
import base64
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import socket
import subprocess
import sys
import time
from urllib.request import Request, urlopen
import cv2
import numpy as np
from .model import resize
from .train import material, read
from decision import BIO, NONBIO

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "results"


def regions(mask):
    n, ids, stats, _ = cv2.connectedComponentsWithStats(mask.astype("uint8"))
    return [(ids == i, stats[i]) for i in range(1, n) if stats[i, 4] >= 16]


def overlap(a, b):
    union = np.count_nonzero(a | b)
    return np.count_nonzero(a & b) / union if union else 0.0


def rectangle(box, shape):
    x, y, r, b = np.rint(box).astype(int)
    mask = np.zeros(shape, bool)
    mask[y:b, x:r] = True
    return mask


def send(url, jpeg, mode):
    payload = json.dumps(
        dict(image=base64.b64encode(jpeg).decode(), mode=mode)
    ).encode()
    start = time.perf_counter()
    with urlopen(
        Request(
            url + "/detect", data=payload, headers={"Content-Type": "application/json"}
        ),
        timeout=60,
    ) as response:
        result = json.load(response)
    return result, (time.perf_counter() - start) * 1000


def audit(row, truth, result, old):
    h, w = truth.shape
    if "evidence_png" in result:
        png = cv2.imdecode(
            np.frombuffer(base64.b64decode(result["evidence_png"]), np.uint8), 0
        )
        pred = cv2.resize(png, (w, h), interpolation=cv2.INTER_NEAREST)
        support = {ci: [a for a, _ in regions(pred == ci)] for ci in (1, 2)}
    else:
        support = {
            ci: [
                rectangle(it["box"], truth.shape)
                for it in result["items"]
                if it["category"] == name
            ]
            for ci, name in ((1, BIO), (2, NONBIO))
        }
    diagnostics = []
    for ci in (1, 2):
        for gt, (x, y, bw, bh, area) in regions(truth == ci):
            iou = max((overlap(gt, p) for p in support[ci]), default=0.0)
            diagnostics.append(
                dict(
                    cls=ci,
                    box=[int(x), int(y), int(x + bw), int(y + bh)],
                    area=int(area),
                    small=bool(area < truth.size * 0.01),
                    best_iou=iou,
                )
            )
    # Map previously missed Bio reference boxes to the nearest unused component box.
    historical = []
    used = set()
    for old_box in old:
        ref = rectangle(
            np.array(old_box) * [w / 640, h / 360, w / 640, h / 360], truth.shape
        )
        scores = [
            (overlap(ref, rectangle(d["box"], truth.shape)), i)
            for i, d in enumerate(diagnostics)
            if d["cls"] == 1 and i not in used
        ]
        match, i = max(scores, default=(0, -1))
        if match >= 0.5:
            used.add(i)
        historical.append(
            dict(
                reference=old_box,
                matched=match >= 0.5,
                iou=diagnostics[i]["best_iou"] if match >= 0.5 else None,
            )
        )
    present = {d["cls"] for d in diagnostics}
    bucket = {
        frozenset(): "empty",
        frozenset([1]): "bio_only",
        frozenset([2]): "non_only",
        frozenset([1, 2]): "mixed",
    }[frozenset(present)]
    if row["split"] == "control":
        bucket = "non_waste"
    return bucket, diagnostics, historical


def run(data, variant, followup=False):
    port_socket = socket.socket()
    port_socket.bind(("127.0.0.1", 0))
    port = port_socket.getsockname()[1]
    port_socket.close()
    url = f"http://127.0.0.1:{port}"
    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "experiments.material_masks.serve",
            variant,
            "--port",
            str(port),
        ],
        cwd=ROOT,
    )
    try:
        for _ in range(200):
            try:
                with urlopen(url + "/healthz", timeout=1):
                    break
            except OSError:
                if process.poll() is not None:
                    raise RuntimeError("API exited")
                time.sleep(0.1)
        rows = [
            r
            for r in json.loads((OUT / "split.json").read_text())
            if r["split"] != "train" and "duplicate_of" not in r
        ]
        if followup:
            rows.extend(
                r
                for r in json.loads((OUT / "fresh-split.json").read_text())
                if "duplicate_of" not in r
            )
        for p in sorted((data / "controls").glob("*.png")):
            rows.append(dict(path=p.name, split="control"))
        assert sum(r["split"] == "control" for r in rows) == 7
        previous = json.loads((ROOT / "docs/clutter/failures.json").read_text())
        outputs = []
        for row in rows:
            if row["split"] == "control":
                image = cv2.imread(str(data / "controls" / row["path"]))
                truth = np.zeros(image.shape[:2], np.uint8)
            else:
                image = read(data, row, "images")
                truth = material(read(data, row, "masks"))
            jpeg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 80])[
                1
            ].tobytes()
            result, ms = send(url, jpeg, "objects")
            assert result["success"] and result["image_size"] == [
                image.shape[1],
                image.shape[0],
            ]
            prev = [
                p["box"]
                for p in previous
                if p["path"] == row["path"]
                and p["category"] == 0
                and p["stage"] == "no localized post-NMS proposal"
            ]
            bucket, regions_found, hist = audit(row, truth, result, prev)
            outputs.append(
                dict(
                    path=row["path"],
                    split=row["split"],
                    bucket=bucket,
                    jpeg_sha256=sha256(jpeg).hexdigest(),
                    ms=ms,
                    response=result,
                    regions=regions_found,
                    historical=hist,
                )
            )
        single, _ = send(url, jpeg, "single")
        (OUT / ((variant + "-followup" if followup else variant) + ".json")).write_text(
            json.dumps(
                dict(examples=outputs, single_control=single), separators=(",", ":")
            )
            + "\n"
        )
    finally:
        process.terminate()
        process.wait(timeout=10)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("variant", choices=["shipped", "384", "768", "targeted"])
    p.add_argument("--followup", action="store_true")
    args = p.parse_args()
    run(args.data, args.variant, args.followup)
