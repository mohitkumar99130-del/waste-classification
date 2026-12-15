"""Select previously unused dates without inspecting pixels, then screen duplicates."""

import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path
import zipfile
import cv2
import numpy as np
from .data import prepare_rows
from .train import read


def prepare(data, out):
    rows = json.loads((out / "split.json").read_text())
    dates = {Path(r["path"]).name[:10] for r in rows}
    z = zipfile.ZipFile(data / "index.zip")
    groups = defaultdict(list)
    for name in sorted(z.namelist()):
        if "/images/" in name and name.endswith(".png"):
            day = Path(name).name[:10]
            if day.startswith("2024-03") and day not in dates:
                groups[(day, name.split("/")[-2])].append(name)
    rank = lambda x: hashlib.sha256(x.encode()).digest()
    members = [min(group, key=rank) for group in groups.values()]
    fresh = []
    for folder in ("background", "organic", "non-organic"):
        fresh.extend(
            dict(path=n, split="fresh")
            for n in sorted(
                (n for n in members if n.split("/")[-2] == folder), key=rank
            )[:10]
        )
    prepare_rows(z, data, fresh)
    seen = [(r["path"], int(r["fingerprint"], 16)) for r in rows]
    for row in fresh:
        image = read(data, row, "images")
        g = cv2.cvtColor(cv2.resize(image, (32, 32)), cv2.COLOR_BGR2GRAY)
        low = cv2.dct(g.astype(np.float32))[:8, :8].ravel()[1:]
        bits = np.packbits(low > np.median(low)).tobytes().hex()
        row["fingerprint"] = bits
        row["prepared_image_sha256"] = hashlib.sha256(image.tobytes()).hexdigest()
        for name, h in seen:
            if (int(bits, 16) ^ h).bit_count() <= 4:
                row["duplicate_of"] = name
                break
        else:
            seen.append((row["path"], int(bits, 16)))
    (out / "fresh-split.json").write_text(json.dumps(fresh, indent=2) + "\n")


if __name__ == "__main__":
    prepare(Path(sys.argv[1]), Path(__file__).parent / "results")
