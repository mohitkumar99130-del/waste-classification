import os, json, base64, io
import cv2, numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import img_to_array
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from ultralytics import YOLO
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

app = FastAPI(title="Waste Detector API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------- CONFIG ----------
MODEL_PATH = r"D:\hackathon project\waste project\waste_model.h5"
CLASS_JSON = r"D:\hackathon project\waste project\class_indices.json"
YOLO_WEIGHTS = "yolov8n.pt"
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

print("Loading classifier...")
if os.path.exists(MODEL_PATH):
    classifier = tf.keras.models.load_model(MODEL_PATH)
else:
    print(f"Warning: Model not found at {MODEL_PATH}")
    classifier = None

idx_to_label = {}
if os.path.exists(CLASS_JSON):
    with open(CLASS_JSON, "r") as f:
        idx_to_label = json.load(f)
    idx_to_label = {int(k): v for k, v in idx_to_label.items()}

print("Loading YOLOv8...")
if os.path.exists(YOLO_WEIGHTS):
    yolo = YOLO(YOLO_WEIGHTS)
else:
    yolo = YOLO("yolov8n.pt")

def prepare_crop(crop_bgr):
    crop = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    crop = cv2.resize(crop, (224,224))
    arr = img_to_array(crop)
    arr = np.expand_dims(arr, axis=0)
    arr = preprocess_input(arr)
    return arr

class DetectionRequest(BaseModel):
    image: str # Base64 encoded image

@app.post("/detect")
async def detect_waste(req: DetectionRequest):
    if not classifier or not yolo:
        raise HTTPException(status_code=500, detail="Models are not loaded.")

    try:
        # Decode base64 image
        image_data = base64.b64decode(req.image.split(",")[-1] if "," in req.image else req.image)
        np_arr = np.frombuffer(image_data, np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        
        if frame is None:
            raise HTTPException(status_code=400, detail="Invalid image data")

        h, w = frame.shape[:2]
        results = yolo(frame, conf=CONF_THRESH, verbose=False)[0]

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
                    inp = prepare_crop(crop)
                    preds = classifier.predict(inp, verbose=0)[0]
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
                except Exception as e:
                    print("Classifier error:", e)
                    continue

        mixed_waste = bool(detected_bio and detected_nonbio)

        return {
            "success": True,
            "detected_bio": list(detected_bio),
            "detected_nonbio": list(detected_nonbio),
            "mixed_waste": mixed_waste,
            "items": display_items,
            "image_size": [w, h]
        }

    except Exception as e:
        print(f"Error during detection: {e}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
