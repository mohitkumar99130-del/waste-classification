"""HTTP API for the versioned EcoVision inference engine."""
from __future__ import annotations
import base64
from binascii import Error as Base64Error
from io import BytesIO
import logging
import os
from typing import Literal

import cv2
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel, Field
from waste_engine import ASSETS, BACKBONE, CONFIG, DETECTOR_WEIGHTS, Engine, SCENE_WEIGHTS, VERSION

app = FastAPI(title="EcoVision Waste Detector", version="2")
log = logging.getLogger(__name__)
engine = Engine()
MAX_REQUEST_BYTES = 2_030_000
MAX_DIM = 1920
BROWSER_ORIGINS = [
    "https://waste-classification-two.vercel.app",
    "https://waste-classification-akatsuki-853b.vercel.app",
    *[origin.strip() for origin in os.getenv("ECOVISION_ALLOWED_ORIGINS", "").split(",") if origin.strip()],
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=BROWSER_ORIGINS,
    allow_origin_regex=r"http://(?:localhost|127\.0\.0\.1|\[::1\])(?::\d+)?",
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


@app.middleware("http")
async def bound_declared_request(request: Request, call_next):
    length = request.headers.get("content-length")
    if request.method == "POST" and request.url.path == "/detect" and length:
        try:
            size = int(length)
        except ValueError:
            return JSONResponse({"detail": "Invalid Content-Length"}, status_code=400)
        if size < 0:
            return JSONResponse({"detail": "Invalid Content-Length"}, status_code=400)
        if size > MAX_REQUEST_BYTES:
            return JSONResponse({"detail": "Image request is too large"}, status_code=413)
    return await call_next(request)


class DetectionRequest(BaseModel):
    image: str = Field(min_length=4, max_length=2_000_000)
    mode: Literal["single", "guided", "objects"] = "objects"


def decode_image(data: str):
    if data.startswith("data:"):
        header, sep, data = data.partition(",")
        if not sep or header not in {"data:image/jpeg;base64", "data:image/png;base64", "data:image/webp;base64"}:
            raise HTTPException(400, "Expected a JPEG, PNG, or WebP image")
    try:
        data = base64.b64decode(data, validate=True)
        with Image.open(BytesIO(data)) as meta:
            if meta.format not in {"JPEG", "PNG", "WEBP"}:
                raise HTTPException(400, "Expected a JPEG, PNG, or WebP image")
            w,h = meta.size
            if min(w,h) < 16 or max(w,h) > MAX_DIM:
                raise HTTPException(400, f"Image dimensions must be between 16 and {MAX_DIM} pixels")
            # OpenCV does not apply EXIF orientation to WebP. Use display-facing
            # pixels here so detector box coordinates agree with the preview.
            if meta.format == "WEBP" and meta.getexif().get(274, 1) != 1:
                oriented = ImageOps.exif_transpose(meta).convert("RGB")
                return cv2.cvtColor(np.asarray(oriented), cv2.COLOR_RGB2BGR)
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    except (Base64Error, UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError, cv2.error) as error:
        raise HTTPException(400, "Invalid image data") from error
    if image is None:
        raise HTTPException(400, "Invalid image data")
    return image


@app.get("/healthz")
def health():
    available = {
        "single": all((ASSETS / name).is_file() for name in (BACKBONE, SCENE_WEIGHTS)),
        "objects": all((ASSETS / name).is_file() for name in (CONFIG, DETECTOR_WEIGHTS)),
    }
    available["guided"] = available["single"]
    return {"status": "ok" if all(available.values()) else "assets_missing",
            "model_version": VERSION, "modes": available}


@app.post("/detect")
def detect_waste(req: DetectionRequest):
    frame = decode_image(req.image)
    try:
        return engine.run(frame, req.mode)
    except Exception as error:
        log.exception("EcoVision inference failed (%s)", req.mode)
        raise HTTPException(503, "Inference is unavailable. Try again later.") from error


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT","8000")))
