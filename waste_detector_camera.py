# waste_detector_camera.py
import os, time, json
import cv2, numpy as np, pygame
import tensorflow as tf
from tensorflow.keras.preprocessing.image import img_to_array
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from ultralytics import YOLO

# ---------- CONFIG ----------
MODEL_PATH = r"D:\downloads\hackathon project\waste project\waste_model.h5"
CLASS_JSON = r"D:\downloads\hackathon project\waste project\class_indices.json"
ALARM_PATH = r"D:\downloads\hackathon project\waste project\alarm.mp3"
CAMERA_URLS = [
    "http://192.168.81.162:8080/video",
    "http://192.168.81.162:8080/shot.jpg",
    0
]
YOLO_WEIGHTS = "yolov8n.pt"
CONF_THRESH = 0.35
CLASSIFY_CONF_THRESH = 0.45
ALARM_COOLDOWN = 3.0

# mapping: fine class -> high-level category
CATEGORY_MAP = {
    # Biodegradable (examples)
    "paper_waste":"Biodegradable","newspaper":"Biodegradable","food_waste":"Biodegradable",
    "coffee_grounds":"Biodegradable","eggshells":"Biodegradable","tea_bags":"Biodegradable",
    "clothing":"Biodegradable","wood_waste":"Biodegradable","paper_cups":"Biodegradable",
    "paper":"Biodegradable","leaf_waste":"Biodegradable","cardboard":"Biodegradable",
    # Non-biodegradable (examples)
    "plastic_water_bottles":"Non-Biodegradable","plastic_bottles":"Non-Biodegradable",
    "plastic_bags":"Non-Biodegradable","glass_food_jars":"Non-Biodegradable","ewaste":"Non-Biodegradable",
    # ... extend as in your dataset
}

# ---------- load classifier and classes ----------
print("Loading classifier...")
classifier = tf.keras.models.load_model(MODEL_PATH)
with open(CLASS_JSON, "r") as f:
    idx_to_label = json.load(f)
# idx_to_label: {"0":"wood_waste", ...} convert int map
idx_to_label = {int(k): v for k, v in idx_to_label.items()}
print("Classes loaded:", len(idx_to_label))

# classifier input shape check (we trained MobileNetV2 => expects (None,224,224,3))
clf_input_shape = classifier.input_shape
print("Classifier input shape:", clf_input_shape)

# ---------- feature preprocessing (we used MobileNetV2 preprocess in training) ----------
def prepare_crop(crop_bgr):
    # BGR -> RGB
    crop = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    crop = cv2.resize(crop, (224,224))
    arr = img_to_array(crop)
    arr = np.expand_dims(arr, axis=0)
    arr = preprocess_input(arr)   # same as training
    return arr

# ---------- load YOLO ----------
print("Loading YOLOv8 (may pull weights)...")
yolo = YOLO(YOLO_WEIGHTS)

# ---------- audio alarm ----------
alarm_enabled = False
if os.path.exists(ALARM_PATH):
    pygame.mixer.init()
    alarm_sound = pygame.mixer.Sound(ALARM_PATH)
    alarm_enabled = True
    print("Alarm loaded.")
else:
    print("No alarm found; alarm disabled.")


last_alarm_time = 0.0

# ---------- open camera (try several options) ----------
cap = None
for src in CAMERA_URLS:
    cap_try = cv2.VideoCapture(src) if isinstance(src, int) else cv2.VideoCapture(src)
    time.sleep(0.7)
    if cap_try.isOpened():
        cap = cap_try
        print("Opened camera source:", src)
        break

if cap is None or not cap.isOpened():
    raise SystemExit("Could not open any camera source. Check phone app, URL, and same WiFi.")

print("Running. Press 'q' to quit.")

# main loop
while True:
    ret, frame = cap.read()
    if not ret or frame is None:
        print("Frame read failed, retrying...")
        cap.release()
        cap = cv2.VideoCapture(CAMERA_URLS[0])  # re-open
        time.sleep(0.5)
        continue

    h, w = frame.shape[:2]
    results = yolo(frame, conf=CONF_THRESH, verbose=False)[0]

    detected_bio = set()
    detected_nonbio = set()
    display_items = []

    # parse YOLO boxes
    if hasattr(results, "boxes") and results.boxes is not None:
        for box in results.boxes:
            try:
                xyxy = box.xyxy[0].cpu().numpy() if hasattr(box.xyxy[0], "cpu") else box.xyxy[0].numpy()
            except Exception:
                xyxy = box.xyxy[0].numpy()
            x1, y1, x2, y2 = map(int, xyxy)
            # clamp
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w-1, x2), min(h-1, y2)
            if x2-x1 < 20 or y2-y1 < 20:
                continue
            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                continue

            # classify crop
            try:
                inp = prepare_crop(crop)
                preds = classifier.predict(inp, verbose=0)[0]
                idx = int(np.argmax(preds))
                label_name = idx_to_label.get(idx, f"class_{idx}")
                conf = float(preds[idx])

                # group to high-level
                cat = CATEGORY_MAP.get(label_name, "Unknown")
                if cat == "Biodegradable":
                    detected_bio.add(label_name)
                elif cat == "Non-Biodegradable":
                    detected_nonbio.add(label_name)

                display_items.append(((x1, y1, x2, y2), label_name, conf, cat))
            except Exception as e:
                print("Classifier error:", e)
                continue

    # alarm logic
    reason_text = None
    if detected_bio and detected_nonbio:
        now = time.time()
        reason_text = f"Mixed waste: Bio={list(detected_bio)} NonBio={list(detected_nonbio)}"
        print(reason_text)
        if alarm_enabled and (now - last_alarm_time) > ALARM_COOLDOWN:
            try:
                alarm_sound.play()
            except Exception as e:
                print("Alarm play error:", e)
            last_alarm_time = now

    # draw results
    for (x1, y1, x2, y2), label_name, conf, cat in display_items:
        col = (50, 200, 50) if cat == "Biodegradable" else ((20, 20, 200) if cat == "Non-Biodegradable" else (200, 200, 50))
        txt = f"{label_name} {int(conf*100)}% ({cat})"
        
        cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2)
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
        cv2.rectangle(frame, (x1, y1 - th - 4), (x1 + tw, y1), col, -1)
        cv2.putText(frame, txt, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

    # overlay summary
    oy = 20
    if detected_bio:
        cv2.putText(frame, "Biodegradable: " + ", ".join(list(detected_bio)), (10, oy), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (50,200,50), 2); oy+=24
    if detected_nonbio:
        cv2.putText(frame, "Non-Biodegradable: " + ", ".join(list(detected_nonbio)), (10, oy), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (20,20,200), 2); oy+=24
    if reason_text:
        cv2.putText(frame, "!!! MIXED WASTE ALERT !!!", (10, oy), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)

    cv2.imshow("Waste Detector (YOLO + Classifier)", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


cap.release()
cv2.destroyAllWindows()
if alarm_enabled:
    pygame.mixer.quit()
