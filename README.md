# EcoVision AI — Smart Waste Classification & Mixed Waste Detector

A real-time waste detection and classification system combining **YOLOv8** object detection (`yolov8n.pt`) with a custom-trained **MobileNetV2** image classifier (`waste_model.h5`, 36 waste classes) to separate **Biodegradable** and **Non-Biodegradable** items and trigger alerts when **mixed waste** is detected.

---

## Project Structure

```text
waste project/
├── api.py                      # FastAPI backend server (POST /detect on port 8000)
├── mock_api.js                 # Node.js mock API on port 8000 for frontend testing without ML models
├── waste_detector_camera.py    # Standalone OpenCV camera detector with pygame audio alarm
├── alarm.mp3                   # Audio alert played when mixed waste is detected
├── waste_model.h5              # Trained MobileNetV2 Keras classifier (36 classes)
├── class_indices.json          # Index-to-label mapping for waste_model.h5
├── yolov8n.pt                  # YOLOv8 nano weights for object localization
├── train_model.py              # Script to train MobileNetV2 on a local image dataset
├── clean_dataset.py            # Utility to remove corrupted images from the dataset
├── check_model.py              # Quick sanity check for waste_model.h5 and class_indices.json
├── dataset.yaml                # YOLOv8 dataset configuration
├── camera_url.txt              # Saved IP camera URL used by the Flask launcher
├── frontend/                   # React + Vite web UI ("EcoVision AI") + Capacitor config
│   ├── src/App.jsx             # Webcam capture, /detect polling, bounding-box overlay, alerts
│   └── package.json
├── project/                    # Legacy Flask UI for entering camera IP and launching detector
│   └── app.py
└── runs/detect/train/          # YOLOv8 training configuration logs (args.yaml)
```

---

## Prerequisites

- **Python 3.10 – 3.12** (recommended for TensorFlow compatibility)
- **Node.js 22.12+** and **npm**
- A webcam (for the React web app or OpenCV mode) or an IP Webcam app URL on the same Wi-Fi network

---

## How to Run

### Option 1: Full Web App (React Frontend + FastAPI AI Backend)

#### 1. Set up Python environment & install backend dependencies
From the repository root:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install fastapi uvicorn pydantic tensorflow ultralytics opencv-python numpy pillow
```

> **macOS/Linux activation:** `source venv/bin/activate`

#### 2. Verify model files
The API loads `waste_model.h5`, `class_indices.json`, and `yolov8n.pt` from the repository root by default. Override the paths with `ECOVISION_MODEL_PATH`, `ECOVISION_CLASS_JSON`, and `ECOVISION_YOLO_WEIGHTS` only if needed.

#### 3. Start the FastAPI backend
```powershell
python api.py
```
The API runs at `http://localhost:8000` (endpoint: `POST /detect`).

#### 4. Start the React frontend
Open a second terminal:

```powershell
cd frontend
npm install
npm run dev
```
Open the local URL printed by Vite (typically `http://localhost:5173`), click **Start Scan**, and allow camera access.

> **Optional:** To point the frontend at a non-default backend URL, set `VITE_API_URL` in `frontend/.env`:
> ```env
> VITE_API_URL=http://localhost:8000
> ```

---

### Option 2: Frontend Quick Test with Mock API (No Python/ML Setup Needed)

To preview the React UI with simulated detections:

1. Start the Node.js mock server from the repository root:
   ```powershell
   node mock_api.js
   ```
2. In a second terminal, run the frontend:
   ```powershell
   cd frontend
   npm install
   npm run dev
   ```

---

### Deploy the frontend on Vercel

The [production EcoVision site](https://waste-classification-two.vercel.app/) already uses the [hosted detection API](https://ecovision-detector.vercel.app/healthz).

Import this repository as a Vite project, set **Root Directory** to `frontend`, and use the default Vite build settings (`npm run build`, output `dist`) with Node.js 22.12 or newer. **Try demo** works without a backend or camera permission, and shows simulated results only.

To enable **Start scan** on the deployed site, deploy the FastAPI detector as a separate Vercel project from the repository root (FastAPI preset, Python 3.12 and Vercel Large Functions support), or use another HTTPS host. Set `VITE_API_URL` in Vercel to that host (without `/detect`), and redeploy. Camera frames will go to that API for classification. For another frontend domain, add its exact origin to the detector's `ECOVISION_ALLOWED_ORIGINS` environment variable and redeploy the detector. For local development the default URL is `http://localhost:8000`.

---

### Option 3: Standalone OpenCV Camera Detector (with Audio Alarm)

Runs locally using OpenCV, draws bounding boxes, and plays `alarm.mp3` when both biodegradable and non-biodegradable items appear together.

1. Install extra dependency if needed:
   ```powershell
   pip install pygame
   ```
2. Update `MODEL_PATH`, `CLASS_JSON`, `ALARM_PATH`, and `CAMERA_URLS` at the top of `waste_detector_camera.py` to match your local folder and camera source (IP camera URL or `0` for built-in webcam).
3. Run:
   ```powershell
   python waste_detector_camera.py
   ```
Press `q` in the video window to quit.

---

### Option 4: Legacy Flask Camera Launcher

1. Install Flask:
   ```powershell
   pip install flask
   ```
2. Update the file paths in `project/app.py` (`CAMERA_FILE` and subprocess script path) for your machine.
3. Run:
   ```powershell
   python project/app.py
   ```
Visit `http://127.0.0.1:5000`, open `/camera`, enter your IP camera stream URL, and click **Start Detection**.

---

## Model Utilities & Training

- **Check saved model & classes:**
  ```powershell
  python check_model.py
  ```
- **Clean corrupted dataset images:**
  Update `DATASET_DIR` in `clean_dataset.py` and run:
  ```powershell
  python clean_dataset.py
  ```
- **Retrain MobileNetV2 classifier:**
  Update `DATASET_DIR`, `MODEL_OUT`, and `CLASS_JSON` in `train_model.py` and run:
  ```powershell
  python train_model.py
  ```

---

## Supported Waste Categories

`class_indices.json` defines **36 fine-grained classes** (e.g., `paper`, `cardboard`, `food_waste`, `leaf_waste`, `plastic_bottles`, `plastic_bags`, `glass_food_jars`, `ewaste`, `metal_cans`, etc.). `api.py` and `waste_detector_camera.py` map detected labels via `CATEGORY_MAP` into **Biodegradable** and **Non-Biodegradable** groups and raise a **Mixed Waste** alert when both appear in the same frame.
