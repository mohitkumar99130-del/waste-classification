"""Summarize saved API responses without loading a model or accessing images."""

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import numpy as np


def summarize(rows):
    groups = defaultdict(
        lambda: defaultdict(lambda: {"n": 0, "alerts": 0, "grounded_alerts": 0})
    )
    audit = defaultdict(Counter)
    for r in rows:
        split = r["split"]
        alert = r["response"]["mixed_waste"]
        g = groups[split][r["bucket"]]
        g["n"] += 1
        g["alerts"] += int(alert)
        hit = {d["cls"] for d in r["regions"] if d["best_iou"] >= 0.25}
        g["grounded_alerts"] += int(alert and hit == {1, 2})
        small = [d for d in r["regions"] if d["cls"] == 1 and d["small"]]
        a = audit[split]
        a["small_bio"] += len(small)
        a["small_bio_hits"] += sum(d["best_iou"] >= 0.25 for d in small)
        for d in r["historical"]:
            a["prior_misses"] += 1
            a["matched_reference"] += int(d["matched"])
            a["recovered_reference"] += int(d["matched"] and d["iou"] >= 0.25)
    times = [r["ms"] for r in rows]
    return dict(
        groups=groups,
        regions=audit,
        first_http_ms=times[0],
        warm_http_p50_p95_ms=np.percentile(times[1:], [50, 95]).tolist(),
    )


if __name__ == "__main__":
    out = Path(__file__).resolve().parent / "results"
    summaries = {}
    ordered = []
    singles = []
    for name in ("shipped", "384", "768"):
        response = json.loads((out / (name + ".json")).read_text())
        rows = response["examples"]
        ordered.append([(r["path"], r["jpeg_sha256"], r["bucket"]) for r in rows])
        singles.append(response["single_control"])
        summaries[name] = summarize(rows)
    assert (
        ordered[0] == ordered[1] == ordered[2]
        and singles[0] == singles[1] == singles[2]
    )
    summaries["weights_sha256"] = hashlib.sha256(
        (out / "material.pt").read_bytes()
    ).hexdigest()
    (out / "summary.json").write_text(json.dumps(summaries, indent=2) + "\n")
