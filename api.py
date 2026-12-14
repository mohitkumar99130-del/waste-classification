import base64
import json
import logging
import os
from binascii import Error as Base64Error
from pathlib import Path
from threading import Lock
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

app = FastAPI(title="Waste Detector API")
logger = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parent
PUBLIC_ORIGINS = (
    "https://waste-classification-two.vercel.app",
    "https://waste-classification-akatsuki-853b.vercel.app",
)
EXTRA_ORIGINS = [origin.strip() for origin in os.getenv("ECOVISION_ALLOWED_ORIGINS", "").split(",") if origin.strip()]


app.add_middleware(
    CORSMiddleware,
    allow_origins=[*PUBLIC_ORIGINS, *EXTRA_ORIGINS],
    allow_origin_regex=r"http://(?:localhost|127\.0\.0\.1|\[::1\])(?::[0-9]+)?",
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

# ---------- CONFIG ----------
MODEL_PATH = Path(os.getenv("ECOVISION_MODEL_PATH", ROOT / "waste_model.h5"))
CLASS_JSON = Path(os.getenv("ECOVISION_CLASS_JSON", ROOT / "class_indices.json"))
YOLO_WEIGHTS = Path(os.getenv("ECOVISION_YOLO_WEIGHTS", ROOT / "yolov8n.pt"))
CONF_THRESH = 0.35

CATEGORY_MAP = {
    # Biodegradable
    "paper_waste":"Biodegradable","newspaper":"Biodegradable","food_waste":"Biodegradable",
    "coffee_grounds":"Biodegradable","eggshells":"Biodegradable","tea_bags":"Biodegradable",
    "clothing":"Biodegradable","wood_waste":"Biodegradable","paper_cups":"Biodegradable",
    "paper":"Biodegradable","leaf_waste":"Biodegradable","cardboard":"Biodegradable",
    # Non-biodegradable
    "plastic_water_bottles":"Non-Biodegradable","plastic_bottles":"Non-Biodegradable",
    "plastic_bags":"Non-Biodegradable","glass_food_jars":"Non-Biodegradable","ewaste":"Non-Biodegradable",
}

_models = None
_model_lock = Lock()
_inference_lock = Lock()


def get_models():
    global _models
    with _model_lock:
        if _models is None:
            os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp")
            os.environ.setdefault("MPLCONFIGDIR", "/tmp/ecovision-matplotlib")
            os.environ.setdefault("XDG_CACHE_HOME", "/tmp/ecovision-cache")
            os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
            os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "1")
            os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
            import tensorflow as tf
            import torch
            from ultralytics import YOLO
            torch.set_num_threads(1)
            with CLASS_JSON.open(encoding="utf-8") as handle:
                labels = {int(key): value for key, value in json.load(handle).items()}
            if not MODEL_PATH.is_file() or not YOLO_WEIGHTS.is_file():
                raise FileNotFoundError("Model files are missing")
            classifier = tf.keras.models.load_model(MODEL_PATH, compile=False)
            detector = YOLO(str(YOLO_WEIGHTS))
            _models = classifier, detector, labels
    return _models


def prepare_crop(crop_bgr, cv2, np):
    crop = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    crop = cv2.resize(crop, (224, 224))
    return np.expand_dims(crop.astype(np.float32) / 127.5 - 1.0, axis=0)


class DetectionRequest(BaseModel):
    image: str = Field(min_length=4, max_length=2_000_000)


@app.get("/healthz")
def health():
    return {"status": "ok"}


@app.post("/detect")
def detect_waste(req: DetectionRequest):
    import cv2
    import numpy as np

    try:
        image_data = base64.b64decode(req.image.rsplit(",", 1)[-1], validate=True)
        frame = cv2.imdecode(np.frombuffer(image_data, np.uint8), cv2.IMREAD_COLOR)
    except (Base64Error, ValueError, cv2.error) as error:
        raise HTTPException(status_code=400, detail="Invalid image data") from error

    if frame is None:
        raise HTTPException(status_code=400, detail="Invalid image data")
    h, w = frame.shape[:2]
    if not (0 < h <= 1920 and 0 < w <= 1920):
        raise HTTPException(status_code=400, detail="Image dimensions exceed the limit")

    try:
        classifier, yolo, idx_to_label = get_models()
        with _inference_lock:
            results = yolo(frame, conf=CONF_THRESH, device="cpu", verbose=False)[0]

        detected_bio = set()
        detected_nonbio = set()
        display_items = []

        if hasattr(results, "boxes") and results.boxes is not None:
            for box in results.boxes:
                try:
                    xyxy = box.xyxy[0].cpu().numpy() if hasattr(box.xyxy[0], "cpu") else box.xyxy[0].numpy()
                except Exception:
                    xyxy = box.xyxy[0].numpy()
                x1, y1, x2, y2 = map(int, xyxy)
                
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w-1, x2), min(h-1, y2)
                if x2-x1 < 20 or y2-y1 < 20:
                    continue
                crop = frame[y1:y2, x1:x2]
                if crop.size == 0:
                    continue

                try:
                    inp = prepare_crop(crop, cv2, np)
                    with _inference_lock:
                        preds = classifier(inp, training=False).numpy()[0]
                    idx = int(np.argmax(preds))
                    label_name = idx_to_label.get(idx, f"class_{idx}")
                    conf = float(preds[idx])

                    cat = CATEGORY_MAP.get(label_name, "Unknown")
                    if cat == "Biodegradable":
                        detected_bio.add(label_name)
                    elif cat == "Non-Biodegradable":
                        detected_nonbio.add(label_name)

                    display_items.append({
                        "box": [x1, y1, x2, y2],
                        "label": label_name,
                        "confidence": conf,
                        "category": cat
                    })
                except Exception:
                    logger.exception("Unable to classify detected object")
                    raise

        mixed_waste = bool(detected_bio and detected_nonbio)

        return {
            "success": True,
            "detected_bio": list(detected_bio),
            "detected_nonbio": list(detected_nonbio),
            "mixed_waste": mixed_waste,
            "items": display_items,
            "image_size": [w, h]
        }

    except Exception as error:
        logger.exception("Detection failed")
        raise HTTPException(status_code=503, detail="Detection is currently unavailable") from error

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
