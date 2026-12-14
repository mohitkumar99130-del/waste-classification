"""Paired CPU pilot. Run from repository root with a prepared data.yaml."""

import argparse
from pathlib import Path
import torch
from ultralytics import YOLO, settings

parser = argparse.ArgumentParser()
parser.add_argument("data", type=Path)
parser.add_argument("output", type=Path)
parser.add_argument("weights", nargs="+", type=Path)
args = parser.parse_args()
settings.update({"sync": False, "wandb": False, "mlflow": False})
torch.set_num_threads(2)
for path in args.weights:
    if not path.is_file():
        raise FileNotFoundError(path)
    YOLO(str(path)).train(
        data=str(args.data.resolve()),
        epochs=5,
        imgsz=320,
        batch=4,
        device="cpu",
        workers=0,
        optimizer="AdamW",
        lr0=0.002,
        amp=False,
        seed=143,
        freeze=10,
        mosaic=0,
        plots=False,
        project=str(args.output.resolve()),
        name=path.stem,
        exist_ok=False,
    )
