"""Render matched source, annotation and API evidence for all follow-up cases."""

import base64
from io import BytesIO
import json
from pathlib import Path
import sys
import cv2
import numpy as np
from PIL import Image, ImageDraw
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen.canvas import Canvas

from .train import read, material
from decision import BIO, NONBIO


def overlay(im, mask):
    rgb = np.asarray(im).copy()
    for ci, color in ((1, (45, 225, 110)), (2, (255, 72, 130))):
        sel = mask == ci
        rgb[sel] = (0.52 * rgb[sel] + 0.48 * np.array(color)).astype("uint8")
    return Image.fromarray(rgb)


def sheet(data, pdf):
    out = Path(__file__).parent / "results"
    rows = [
        json.loads((out / (n + "-followup.json")).read_text())["examples"]
        for n in ("shipped", "targeted")
    ]
    c = Canvas(str(pdf), pagesize=(790, 650))
    c.setTitle("EcoVision matched API evidence")
    for i, (base, candidate) in enumerate(zip(*rows)):
        if i % 4 == 0:
            if i:
                c.showPage()
            c.setFont("Helvetica-Bold", 18)
            c.drawString(24, 618, "EcoVision   |   Matched API evidence")
            c.setFont("Helvetica", 9)
            c.drawString(
                24,
                600,
                "Green = Bio    Pink = Non-Bio    Gray = Unknown    Colored masks show accepted pixels. Orange text identifies an alert.",
            )
            for j, title in enumerate(
                [
                    "Input JPEG",
                    "Source annotation",
                    "Shipped YOLOv8n",
                    "Targeted segmentation",
                ]
            ):
                c.drawString(24 + j * 192, 580, title)
        y = 550 - (i % 4) * 131
        r = base
        if r["split"] == "control":
            raw = cv2.imread(str(data / "controls" / r["path"]))
            mask = np.zeros(raw.shape[:2], np.uint8)
        else:
            raw = read(data, r, "images")
            mask = material(read(data, r, "masks"))
        jpeg = cv2.imencode(".jpg", raw, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
        im = Image.open(BytesIO(jpeg)).convert("RGB")
        boxes = im.copy()
        draw = ImageDraw.Draw(boxes)
        for item in base["response"]["items"]:
            col = {BIO: "#2de16e", NONBIO: "#ff4882"}.get(item["category"], "#bbbbbb")
            draw.rectangle(item["box"], outline=col, width=4)
        pred = candidate["response"].get("evidence_png")
        m = (
            cv2.imdecode(np.frombuffer(base64.b64decode(pred), np.uint8), 0)
            if pred
            else np.zeros(mask.shape, np.uint8)
        )
        m = cv2.resize(m, im.size, interpolation=cv2.INTER_NEAREST)
        c.setFont("Helvetica", 9)
        c.drawString(
            24,
            y + 10,
            f"{i + 1:02d}   {r['split']}   {r['bucket']}   {Path(r['path']).name}",
        )
        for j, v in enumerate([im, overlay(im, mask), boxes, overlay(im, m)]):
            v.thumbnail((320, 180))
            buf = BytesIO()
            v.save(buf, format="JPEG", quality=78)
            buf.seek(0)
            c.drawImage(
                ImageReader(buf),
                24 + j * 192,
                y - 97,
                183,
                98,
                preserveAspectRatio=True,
                anchor="c",
            )
        if candidate["response"]["mixed_waste"]:
            c.setFillColorRGB(0.72, 0.29, 0)
            c.drawString(600, y - 108, "Mixed alert")
            c.setFillColorRGB(0, 0, 0)
        c.setFont("Helvetica", 7)
        c.drawString(
            24,
            13,
            "Bin photos/masks: F. Wolling & G. Pal, TU Wien, CC BY 4.0 (10.48436/27k90-dvw73); resized and overlaid. Other credits: controls.json.",
        )
    c.save()


if __name__ == "__main__":
    sheet(Path(sys.argv[1]), Path(sys.argv[2]))
