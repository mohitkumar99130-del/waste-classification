"""Read only selected CC BY 4.0 TU Wien members using verified archive byte ranges."""

import concurrent.futures
import hashlib
import io
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import zipfile
import zlib

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
URL = "https://researchdata.tuwien.at/records/27k90-dvw73/files/TUW_2024-SmartTrashCan_Organic_Waste_Dataset.zip"
SIZE = 5498289010
EXTRA = {"2024-01-18", "2024-01-19", "2024-01-25", "2024-02-05"}


def fetch(start, end):
    cmd = [
        "curl",
        "-fsSL",
        "--retry",
        "4",
        "--retry-delay",
        "3",
        "--max-time",
        "100",
        "-r",
        f"{start}-{end}",
        URL + f"?range={start}-{end}",
    ]
    data = subprocess.check_output(cmd)
    if len(data) != end - start + 1:
        raise ValueError("Incomplete archive range")
    return data


def member(info):
    start = info.header_offset
    raw = fetch(start, start + info.compress_size + 256)
    assert raw[:4] == b"PK\x03\x04"
    n, extra = struct.unpack_from("<HH", raw, 26)
    start = 30 + n + extra
    data = zlib.decompress(raw[start : start + info.compress_size], -15)
    assert len(data) == info.file_size and zlib.crc32(data) == info.CRC
    return data


def prepare_rows(archive, out, rows):
    def prepare(row):
        stem = Path(row["path"]).stem
        for kind in ("images", "masks"):
            path = out / kind / (stem + ".png")
            path.parent.mkdir(exist_ok=True)
            if path.exists():
                continue
            data = member(archive.getinfo(row["path"].replace("/images/", f"/{kind}/")))
            if kind == "images" and "sha256" in row:
                assert hashlib.sha256(data).hexdigest() == row["sha256"]
            image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            h, w = image.shape[:2]
            image = cv2.resize(
                image,
                (round(768 * w / max(h, w)), round(768 * h / max(h, w))),
                interpolation=cv2.INTER_NEAREST if kind == "masks" else cv2.INTER_AREA,
            )
            assert cv2.imwrite(str(path), image)
        return row

    with concurrent.futures.ThreadPoolExecutor(5) as pool:
        list(pool.map(prepare, rows))


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    index = out / "index.zip"
    with index.open("wb") as f:
        f.seek(SIZE - 262144)
        f.write(fetch(SIZE - 262144, SIZE - 1))
    archive = zipfile.ZipFile(index)
    parent = json.loads((ROOT / "docs/clutter/manifest.json").read_text())
    rows = [
        dict(path=r["path"], split=r["split"], sha256=r["sha256"])
        for r in parent
        if r["split"] in ("train", "val")
        and r["session"] not in EXTRA
        and "excluded" not in r
    ]
    for p in sorted(archive.namelist()):
        if (
            "/images/non-organic/" in p
            and p.endswith(".png")
            and Path(p).name[:10] in EXTRA
        ):
            rows.append(dict(path=p, split="extra"))
    prepare_rows(archive, out, rows)
    (out / "rows.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
