"""Time only model forward passes on the same JPEG-decoded follow-up frames."""
import json
import sys
from pathlib import Path
from time import perf_counter
import cv2
import numpy as np
import torch
from waste_engine import Detector,ASSETS
from .model import MaskDetector,resize
from .train import read
from .evaluate import OUT


@torch.inference_mode()
def profile(data):
    torch.set_num_threads(1)
    base=Detector(ASSETS)
    model=MaskDetector(OUT/"targeted/material.pt",768).model
    rows=json.loads((OUT/"targeted-followup.json").read_text())["examples"]
    results=[]
    for i,row in enumerate([rows[0],*rows]):
        img=cv2.imread(str(data/"controls"/row["path"])) if row["split"]=="control" else read(data,row,"images")
        frame=cv2.imdecode(cv2.imencode(".jpg",img,[cv2.IMWRITE_JPEG_QUALITY,80])[1],cv2.IMREAD_COLOR)
        raw=base.yolo.predict(frame,conf=min(base.thresholds),imgsz=base.image_size,device="cpu",max_det=60,agnostic_nms=True,verbose=False)[0]
        tensor=torch.from_numpy(resize(frame,768).transpose(2,0,1).copy()).float().unsqueeze(0)/255
        start=perf_counter()
        model(tensor)
        ms=(perf_counter()-start)*1000
        if i:
            results.append(dict(path=row["path"],shipped_ms=raw.speed["inference"],targeted_ms=ms))
    (OUT/"forward-timing.json").write_text(json.dumps(results,indent=2)+"\n")
if __name__=="__main__":
    profile(Path(sys.argv[1]))
