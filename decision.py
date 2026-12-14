"""Shared, model-independent EcoVision decisions."""
from __future__ import annotations
from math import isfinite

BIO = "Biodegradable"
NONBIO = "Non-Biodegradable"
UNKNOWN = "Unknown"
GROUPS = (BIO, NONBIO, UNKNOWN)


def intersection_over_smaller(a, b):
    overlap = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return overlap / area if area > 0 else 0.0


def scene_estimate(probabilities, threshold):
    """Predict the group only if its summed probability clears validation cutoff."""
    values = tuple(float(v) for v in probabilities)
    if len(values) != len(GROUPS) or any(not isfinite(v) or not 0 <= v <= 1 for v in values):
        return None
    ix = max(range(len(values)), key=values.__getitem__)
    if ix == 2 or values[ix] < threshold:
        return None
    return {"category": GROUPS[ix], "confidence": values[ix], "source": "whole_frame"}


def object_results(rows, width, height, thresholds, min_px=8):
    """Convert detector xyxy/conf/class rows, suppress conflicting boxes and build the alert."""
    valid = []
    for raw in rows:
        if len(raw) != 6:
            continue
        x1, y1, x2, y2, score, category = map(float, raw)
        if not all(isfinite(v) for v in (x1, y1, x2, y2, score, category)) or not category.is_integer() or not 0 <= score <= 1:
            continue
        ci = int(category)
        if ci not in range(len(GROUPS)) or score < thresholds[ci]:
            continue
        box = [max(0, min(width, round(x1))), max(0, min(height, round(y1))),
               max(0, min(width, round(x2))), max(0, min(height, round(y2)))]
        if min(box[2] - box[0], box[3] - box[1]) < min_px:
            continue
        group = GROUPS[ci]
        valid.append({"box": box, "label": "Uncertain waste" if ci == 2 else group + " waste",
                      "category": group, "confidence": score})
    valid.sort(key=lambda x: (-x["confidence"], x["category"], x["box"]))
    items = []
    for item in valid:
        if any(intersection_over_smaller(item["box"], kept["box"]) >= .72 for kept in items):
            continue
        items.append(item)
    bio = [x for x in items if x["category"] == BIO]
    non = [x for x in items if x["category"] == NONBIO]
    return {
        "items": items,
        "detected_bio": sorted({x["label"] for x in bio}),
        "detected_nonbio": sorted({x["label"] for x in non}),
        "mixed_waste": any(intersection_over_smaller(x["box"], y["box"]) < .30 for x in bio for y in non),
    }
