"""Lazy loading and prediction for EcoVision v2. Public requests never train or download models."""
from __future__ import annotations
import json
import os
from pathlib import Path
from threading import Lock
import cv2
import numpy as np
from decision import GROUPS, object_results, scene_estimate

ASSETS = Path(os.getenv("ECOVISION_ASSET_DIR", Path(__file__).resolve().parent))
VERSION = "ecovision-v2"
CONFIG = "model-v2.json"
SCENE_WEIGHTS = "scene-head.npz"
DETECTOR_WEIGHTS = "waste-v2.pt"
BACKBONE = "waste_model.h5"

os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/ecovision-matplotlib")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp/ecovision-cache")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "1")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
cv2.setNumThreads(1)


def scene_input(frame):
    # Kept identical to scripts/train_scene.py.
    small = cv2.resize(frame, (224, 224), interpolation=cv2.INTER_LINEAR)
    return cv2.cvtColor(small, cv2.COLOR_BGR2RGB).astype(np.float32) / 127.5 - 1.0


class SceneModel:
    def __init__(self, assets):
        import tensorflow as tf
        with np.load(assets / SCENE_WEIGHTS, allow_pickle=False) as head:
            self.mean, self.scale, self.weights, self.bias, self.group = (
                head[k] for k in ("mean", "scale", "weights", "bias", "group"))
            self.threshold = float(head["threshold"])
        if not (self.mean.shape == self.scale.shape == (1280,) and self.weights.shape[0] == 1280
                and self.weights.shape[1:] == self.bias.shape == self.group.shape
                and set(self.group.tolist()) == {0, 1, 2} and (self.scale > 0).all()
                and all(np.isfinite(p).all() for p in (self.mean,self.scale,self.weights,self.bias))
                and 0 < self.threshold < 1):
            raise ValueError("Invalid scene model")
        old = tf.keras.models.load_model(assets / BACKBONE, compile=False)
        self.encoder = tf.keras.Sequential((old.layers[0], tf.keras.layers.GlobalAveragePooling2D()))

        @tf.function(input_signature=[tf.TensorSpec([None, 224, 224, 3], tf.float32)], reduce_retracing=True)
        def feature(x):
            return self.encoder(x, training=False)

        self.feature = feature

    def predict_frames(self, frames):
        feats = self.feature(np.stack([scene_input(frame) for frame in frames])).numpy()
        x = np.clip((feats - self.mean) / self.scale, -8, 8)
        logits = x @ self.weights + self.bias
        proba = np.exp(logits - logits.max(axis=1, keepdims=True))
        proba /= proba.sum(axis=1, keepdims=True)
        return [scene_estimate([float(row[self.group == i].sum()) for i in range(3)], self.threshold)
                for row in proba]



class Detector:
    def __init__(self, assets):
        import torch
        from ultralytics import YOLO
        torch.set_num_threads(int(os.getenv("ECOVISION_TORCH_THREADS", "1")))
        path = assets / DETECTOR_WEIGHTS
        if not path.is_file():
            raise FileNotFoundError("Waste detector weights not present")
        config = json.loads((assets / CONFIG).read_text(encoding="utf-8"))
        self.thresholds = tuple(float(x) for x in config["thresholds"])
        self.image_size = int(config["image_size"])
        if len(self.thresholds) != len(GROUPS) or any(not 0 < v < 1 for v in self.thresholds) or not 320 <= self.image_size <= 960:
            raise ValueError("Invalid detector configuration")
        self.yolo = YOLO(str(path))
        if tuple(self.yolo.names[i] for i in range(len(GROUPS))) != GROUPS:
            raise ValueError("Wrong detector label order")

    def raw(self, frame):
        result = self.yolo.predict(frame, conf=min(self.thresholds), imgsz=self.image_size, device="cpu",
                                   max_det=60, agnostic_nms=True, verbose=False)[0]
        return result.boxes.data.cpu().numpy()

    def predict(self, frame):
        h,w = frame.shape[:2]
        return object_results(self.raw(frame), w, h, self.thresholds)


class Engine:
    def __init__(self, assets=ASSETS):
        self.assets = assets
        self.scene = None
        self.detector = None
        self.scene_lock = Lock()
        self.detector_lock = Lock()

    def run(self, frame, mode):
        slots = None
        if mode in {"single", "guided"}:
            with self.scene_lock:
                if self.scene is None:
                    self.scene = SceneModel(self.assets)
                if mode == "single":
                    frame_estimate = self.scene.predict_frames([frame])[0]
                    data = {"items": [], "detected_bio": [], "detected_nonbio": [], "mixed_waste": False}
                else:
                    # User-required layout: one item on each side, with a narrow empty centre.
                    midpoint = frame.shape[1] // 2
                    gap = frame.shape[1] // 55
                    left, right = self.scene.predict_frames([frame[:, :midpoint-gap], frame[:, midpoint+gap:]])
                    slots = {"left": left, "right": right}
                    groups = {side["category"] for side in slots.values() if side is not None}
                    data = {"items": [], "detected_bio": [], "detected_nonbio": [], "mixed_waste": all(x in groups for x in GROUPS[:2])}
                    frame_estimate = None
        else:
            with self.detector_lock:
                if self.detector is None:
                    self.detector = Detector(self.assets)
                data = self.detector.predict(frame)
            frame_estimate = None
        h,w = frame.shape[:2]
        return {**data, "success": True, "model_version": VERSION, "mode": mode,
                "frame_estimate": frame_estimate, "slot_estimates": slots, "image_size": [w, h]}
