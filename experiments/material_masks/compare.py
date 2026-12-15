"""Compare the final matched follow-up without reopening images."""

import hashlib
import json
from pathlib import Path
from .summary import summarize


def main():
    out = Path(__file__).parent / "results"
    outputs = {
        v: json.loads((out / (v + "-followup.json")).read_text())
        for v in ("shipped", "targeted")
    }
    signatures = [
        [(r["path"], r["jpeg_sha256"], r["bucket"]) for r in v["examples"]]
        for v in outputs.values()
    ]
    assert signatures[0] == signatures[1]
    assert outputs["shipped"]["single_control"] == outputs["targeted"]["single_control"]
    summary = {v: summarize(result["examples"]) for v, result in outputs.items()}
    for v, result in outputs.items():
        summary[v]["non_waste_with_any_material"] = sum(
            bool(r["response"]["items"])
            for r in result["examples"]
            if r["bucket"] == "non_waste"
        )
    summary["checkpoint_sha256"] = hashlib.sha256(
        (out / "targeted/material.pt").read_bytes()
    ).hexdigest()
    (out / "comparison.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
