"""CPU-only semantic segmentation experiment. Inputs are OpenCV BGR arrays."""

import base64
import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from decision import BIO, NONBIO


def block(a, b, dilation=1):
    return nn.Sequential(
        nn.Conv2d(a, b, 3, padding=dilation, dilation=dilation, bias=False),
        nn.BatchNorm2d(b),
        nn.ReLU(inplace=True),
        nn.Conv2d(b, b, 3, padding=1, bias=False),
        nn.BatchNorm2d(b),
        nn.ReLU(inplace=True),
    )


class MaterialNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.e1 = block(3, 12)
        self.e2 = block(12, 20)
        self.e3 = block(20, 32)
        self.center = block(32, 48, 2)
        self.d3 = block(80, 32)
        self.d2 = block(52, 20)
        self.d1 = block(32, 12)
        self.head = nn.Conv2d(12, 3, 1)

    def forward(self, x):
        a = self.e1(x)
        b = self.e2(F.max_pool2d(a, 2))
        c = self.e3(F.max_pool2d(b, 2))
        x = self.center(F.max_pool2d(c, 2))
        for layer, skip in ((self.d3, c), (self.d2, b), (self.d1, a)):
            x = layer(
                torch.cat(
                    (
                        F.interpolate(
                            x,
                            size=skip.shape[-2:],
                            mode="bilinear",
                            align_corners=False,
                        ),
                        skip,
                    ),
                    dim=1,
                )
            )
        return self.head(x)


def resize(frame, edge, method=cv2.INTER_AREA):
    h, w = frame.shape[:2]
    return cv2.resize(
        frame,
        (max(1, round(w * edge / max(w, h))), max(1, round(h * edge / max(w, h)))),
        interpolation=method,
    )


class MaskDetector:
    def __init__(self, weights, edge):
        self.model = MaterialNet().eval()
        self.model.load_state_dict(
            torch.load(weights, map_location="cpu", weights_only=True)
        )
        self.edge = edge

    @torch.inference_mode()
    def predict(self, frame):
        h, w = frame.shape[:2]
        small = resize(frame, self.edge)
        tensor = (
            torch.from_numpy(small.transpose(2, 0, 1).copy()).float().unsqueeze(0) / 255
        )
        scores = self.model(tensor).softmax(1)[0].numpy()
        classes = scores.argmax(0)
        kept = np.zeros(classes.shape, np.uint8)
        items = []
        for ci, name in enumerate((BIO, NONBIO), 1):
            valid = np.uint8((classes == ci) & (scores[ci] >= 0.75))
            _, ids, stats, _ = cv2.connectedComponentsWithStats(valid)
            for j, (x, y, bw, bh, area) in enumerate(stats[1:], 1):
                if area < valid.size * 0.0015:
                    continue
                region = ids == j
                confidence = float(scores[ci, region].mean())
                if confidence < 0.8:
                    continue
                kept[region] = ci
                box = [
                    round(x * w / valid.shape[1]),
                    round(y * h / valid.shape[0]),
                    round((x + bw) * w / valid.shape[1]),
                    round((y + bh) * h / valid.shape[0]),
                ]
                items.append(
                    dict(
                        category=name,
                        label=name + " region",
                        box=box,
                        confidence=confidence,
                    )
                )
        names = {v["category"] for v in items}
        png = cv2.imencode(".png", kept)[1]
        return dict(
            items=items,
            detected_bio=[BIO] if BIO in names else [],
            detected_nonbio=[NONBIO] if NONBIO in names else [],
            mixed_waste=len(names) == 2,
            evidence_png=base64.b64encode(png).decode(),
            experiment="material-mask-" + str(self.edge),
        )
