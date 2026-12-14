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
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel, Field
from starlette.datastructures import Headers
from waste_engine import ASSETS, BACKBONE, CONFIG, DETECTOR_WEIGHTS, Engine, SCENE_WEIGHTS, VERSION

app = FastAPI(title="EcoVision Waste Detector", version="2.1")
log = logging.getLogger(__name__)
engine = Engine()
MAX_REQUEST_BYTES = 2_030_000
MAX_DIM = 1920
BROWSER_ORIGINS = [
    "https://waste-classification-two.vercel.app",
    "https://waste-classification-akatsuki-853b.vercel.app",
    *[origin.strip() for origin in os.getenv("ECOVISION_ALLOWED_ORIGINS", "").split(",") if origin.strip()],
]
class DetectBodyLimit:
    def __init__(self, app, limit):
        self.app, self.limit = app, limit

    async def __call__(self, scope, receive, send):
        if (scope["type"] != "http" or scope.get("method") != "POST"
                or scope.get("path","").rstrip("/").split("/")[-1] != "detect"):
            return await self.app(scope, receive, send)

        async def reject(code, detail):
            return await JSONResponse({"detail": detail}, status_code=code)(scope, receive, send)

        raw_length = Headers(scope=scope).get("content-length")
        if raw_length is not None:
            try:
                declared = int(raw_length)
                if declared < 0:
                    raise ValueError
            except ValueError:
                return await reject(400, "Invalid Content-Length")
            if declared > self.limit:
                return await reject(413, "Image request is too large")
        body = bytearray()
        while True:
            event = await receive()
            if event["type"] == "http.disconnect":
                return
            chunk = event.get("body", b"")
            if len(body) + len(chunk) > self.limit:
                return await reject(413, "Image request is too large")
            body.extend(chunk)
            if not event.get("more_body", False):
                break
        sent = False

        async def replay():
            nonlocal sent
            if sent:
                return await receive()
            sent = True
            payload = bytes(body)
            body.clear()
            return {"type": "http.request", "body": payload, "more_body": False}

        return await self.app(scope, replay, send)


app.add_middleware(DetectBodyLimit, limit=MAX_REQUEST_BYTES)
app.add_middleware(
    CORSMiddleware,
    allow_origins=BROWSER_ORIGINS,
    allow_origin_regex=r"http://(?:localhost|127\.0\.0\.1|\[::1\])(?::\d+)?",
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

class DetectionRequest(BaseModel):
    image: str = Field(min_length=4, max_length=2_000_000)
    mode: Literal["single", "guided", "objects"] = "objects"


@app.exception_handler(RequestValidationError)
async def safe_validation_error(_request: Request, exc: RequestValidationError):
    # Validation errors may include the received image string or fragments of invalid JSON.
    # Return only an allowlisted classification, without echoing any request input.
    details = [{"loc": [v for v in e["loc"] if isinstance(v, int) or v in ("body", "image", "mode")],
                "type": e["type"]} for e in exc.errors()]
    return JSONResponse({"detail": details}, status_code=422)


def decode_image(data: str):
    expected_format = None
    media_formats = {"data:image/jpeg;base64": "JPEG", "data:image/png;base64": "PNG",
                     "data:image/webp;base64": "WEBP"}
    if data.startswith("data:"):
        header, sep, data = data.partition(",")
        if not sep or header not in media_formats:
            raise HTTPException(400, "Expected a JPEG, PNG, or WebP image")
        expected_format = media_formats[header]
    try:
        data = base64.b64decode(data, validate=True)
        with Image.open(BytesIO(data)) as meta:
            if meta.format not in {"JPEG", "PNG", "WEBP"}:
                raise HTTPException(400, "Expected a JPEG, PNG, or WebP image")
            if expected_format is not None and meta.format != expected_format:
                raise HTTPException(400, "The image does not match the declared format")
            if getattr(meta, "is_animated", False):
                raise HTTPException(400, "Choose a still image")
            w,h = meta.size
            if min(w,h) < 16 or max(w,h) > MAX_DIM:
                raise HTTPException(400, f"Image dimensions must be between 16 and {MAX_DIM} pixels")
            if "A" in meta.getbands() or "transparency" in meta.info:
                rgba = ImageOps.exif_transpose(meta).convert("RGBA")
                flat = Image.alpha_composite(Image.new("RGBA", rgba.size, (0,0,0,255)), rgba)
                return cv2.cvtColor(np.asarray(flat.convert("RGB")), cv2.COLOR_RGB2BGR)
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
    state = {"status": "ok" if all(available.values()) else "assets_missing",
             "model_version": VERSION, "modes": available, "checks": "asset_presence_only"}
    return state if all(available.values()) else JSONResponse(state, status_code=503)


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
