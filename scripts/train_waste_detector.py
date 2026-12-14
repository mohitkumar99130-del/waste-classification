"""Fine-tune a waste detector from a prepared TACO train/validation split."""
import argparse
import os
from pathlib import Path

parser=argparse.ArgumentParser()
parser.add_argument("--data",type=Path,required=True)
parser.add_argument("--base",type=Path,default=Path("yolov8n.pt"))
parser.add_argument("--output",type=Path,default=Path("training-runs"))
p=parser.parse_args()
os.environ.setdefault("YOLO_CONFIG_DIR","/tmp/ecovision-training")
from ultralytics import YOLO, settings
import torch

torch.set_num_threads(4)
settings.update({"sync":False,"wandb":False,"mlflow":False,"neptune":False,"comet":False})
YOLO(str(p.base.resolve())).train(data=str(p.data.resolve()),epochs=9,imgsz=384,batch=12,
    workers=0,device="cpu",freeze=10,patience=5,optimizer="AdamW",lr0=.002,
    cos_lr=True,close_mosaic=2,mosaic=.35,mixup=0,amp=False,seed=143,
    plots=False,project=str(p.output.resolve()),name="waste-v2",exist_ok=False)
