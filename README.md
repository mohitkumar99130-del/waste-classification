# EcoVision AI · Waste Scanner

EcoVision has three scan modes rather than forcing a general-purpose object detector to find every frame:

- **Single item** estimates the waste group of one centered item. A calibrated waste-specific head can abstain. It is a frame estimate, never a fabricated bounding box.
- **Two items (guided)** estimates one explicitly positioned item on each side. It is the preferred mode for a two-item demo.
- **Multiple items** finds annotated-style litter boxes with a waste-specific detector. Only distinct, confident biodegradable and non-biodegradable boxes can trigger a mixed alert. Unrestricted mixed alerts are experimental. Uncertain items do not trigger it.

The browser supports live camera and photo selection. The offline demo is clearly labeled and never calls the model. This is a prototype: model scores are not guaranteed accuracy or recycling guidance.

## Run locally

Use Python 3.12 and the pinned CPU dependencies in `pyproject.toml`. On Linux x86-64:

```sh
uv sync
uv run uvicorn api:app --host 127.0.0.1 --port 8000
```

In a second shell:

```sh
cd frontend
npm ci
npm run dev
```

Open the Vite URL. Use `VITE_API_URL` to override the detector origin. The browser needs localhost or HTTPS for camera access. Set `ECOVISION_ALLOWED_ORIGINS` on the API for an additional approved frontend origin.

Use `GET /healthz` to check the model version and asset readiness; it does not warm the ML model. Use `POST /detect` with JSON `{ "mode": "single" | "guided" | "objects", "image": "<JPEG/PNG/WebP as base64 or data URL>" }`. The default for older callers is `objects`. Single mode returns `frame_estimate` or `null`, guided mode returns two `slot_estimates`, and object mode returns real boxes and a mixed flag. Images are processed in memory, not saved by the service. Invalid input returns 400/413/422 and inference failures return 503.

## Test and deploy

```sh
uv run python -m unittest discover -s tests -v
cd frontend && npm ci && npm run lint && npm run build
```

Deploy the FastAPI project from the repo root, then the Vite project from `frontend`. The cloud function requires the existing large-Python-function setting. Verify both API modes and the frontend before switching traffic. See [v2.1 release and verification](docs/model-v2-1.md) and [baseline methodology](docs/model-v2.md).

The original H5 backbone and code paths remain for provenance. `train_model.py`, `waste_detector_camera.py`, the archived Flask launcher in `project/`, and the original placeholder YOLO dataset YAML are legacy experiments, not enabled by the v2 web service. No improvement claim is made for those paths.
