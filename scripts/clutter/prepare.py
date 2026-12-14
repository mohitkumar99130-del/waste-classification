"""Prepare a session-disjoint TU Wien development pilot from the original ZIP."""

import argparse
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import json
import zipfile

import cv2
import numpy as np


def select(archive):
    dates = defaultdict(list)
    for name in sorted(archive.namelist()):
        if "/images/" in name and name.endswith(".png"):
            dates[Path(name).name[:10]].append(name)
    # Select up to one image per day per folder. Keep whole months disjoint.
    rows = []
    for day, names in sorted(dates.items()):
        split = {"01": "train", "02": "train", "03": "val", "04": "reserve"}.get(
            day[5:7]
        )
        if not split:
            continue
        for category in ("background", "organic", "non-organic"):
            choices = [n for n in names if n.split("/")[-2] == category]
            if choices:
                rows.append(
                    dict(
                        path=min(choices, key=lambda n: sha256(n.encode()).digest()),
                        session=day,
                        household="TUW-1",
                        split=split,
                        folder=category,
                    )
                )
    # Bound CPU experiment cost, stratify selection without inspecting pixels.
    for split, limit in (("train", 18), ("val", 8), ("reserve", 8)):
        for category in ("background", "organic", "non-organic"):
            subset = [
                r for r in rows if r["split"] == split and r["folder"] == category
            ]
            yield from sorted(
                subset, key=lambda r: sha256(r["path"].encode()).digest()
            )[:limit]


def prepare(archive, out):
    manifest = []
    fingerprints = []
    for row in select(archive):
        manifest.append(row)
        if row["split"] == "reserve":
            continue
        raw = archive.read(row["path"])
        frame = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        gray = cv2.cvtColor(cv2.resize(frame, (32, 32)), cv2.COLOR_BGR2GRAY)
        low = cv2.dct(gray.astype(np.float32))[:8, :8].flatten()[1:]
        fingerprint = low > np.median(low)
        row["sha256"] = sha256(raw).hexdigest()
        if any(np.count_nonzero(fingerprint != other) <= 4 for other in fingerprints):
            row["excluded"] = "near duplicate"
            continue
        fingerprints.append(fingerprint)
        mask = archive.read(row["path"].replace("/images/", "/masks/"))
        mask = cv2.imdecode(np.frombuffer(mask, np.uint8), cv2.IMREAD_COLOR)
        h, w = frame.shape[:2]
        assert mask.shape == frame.shape
        boxes = []
        for cls, bgr in enumerate(((112, 224, 131), (94, 53, 255))):
            binary = np.uint8(np.all(mask == bgr, axis=2))
            _, _, stats, _ = cv2.connectedComponentsWithStats(binary)
            for x, y, bw, bh, area in stats[1:].tolist():
                if area >= 16:
                    boxes.append(
                        [cls, (x + bw / 2) / w, (y + bh / 2) / h, bw / w, bh / h]
                    )
        row["proxy_boxes"] = boxes
        name = Path(row["path"]).stem
        for kind in ("images", "labels"):
            (out / kind / row["split"]).mkdir(parents=True, exist_ok=True)
        small = cv2.resize(
            frame,
            (round(w * 640 / max(h, w)), round(h * 640 / max(h, w))),
            interpolation=cv2.INTER_AREA,
        )
        assert cv2.imwrite(str(out / "images" / row["split"] / (name + ".jpg")), small)
        (out / "labels" / row["split"] / (name + ".txt")).write_text(
            "".join(" ".join(map(str, b)) + "\n" for b in boxes)
        )
    (out / "data.yaml").write_text(
        f"path: {out.resolve()}\ntrain: images/train\nval: images/val\nnames: [Biodegradable, Non-Biodegradable, Unknown]\n"
    )
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("zip", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    with zipfile.ZipFile(args.zip) as archive:
        prepare(archive, args.out)
