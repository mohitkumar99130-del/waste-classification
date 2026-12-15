"""Retrieve the fixed non-waste evaluation panel with pinned checksums."""

from hashlib import sha256
from pathlib import Path
import json
import subprocess
import sys

SOURCE = (
    "https://raw.githubusercontent.com/scikit-image/scikit-image/v0.25.2/skimage/data"
)


def fetch(out):
    out.mkdir(parents=True, exist_ok=True)
    for row in json.loads((Path(__file__).parent / "controls.json").read_text()):
        raw = subprocess.check_output(
            ["curl", "-fsSL", "--retry", "3", SOURCE + "/" + row["upstream"]]
        )
        if sha256(raw).hexdigest() != row["sha256"]:
            raise ValueError("Unexpected control image: " + row["upstream"])
        (out / row["file"]).write_bytes(raw)


if __name__ == "__main__":
    fetch(Path(sys.argv[1]) / "controls")
