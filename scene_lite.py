"""Resource-bounded scene inference with LiteRT. Assumes caller serializes access."""
from pathlib import Path
import cv2
import numpy as np
from decision import scene_estimate

BACKBONE = "scene-encoder.tflite"
SCENE_WEIGHTS = "scene-head.npz"


def scene_input(frame):
    small = cv2.resize(frame, (224, 224), interpolation=cv2.INTER_LINEAR)
    return cv2.cvtColor(small, cv2.COLOR_BGR2RGB).astype(np.float32) / 127.5 - 1.0


def no_visual_detail(frame):
    # JPEG/video quantization can move uniform colors by a code value. Check native channels;
    # grayscale thresholds would erase an isoluminant but visible colored pattern.
    if frame.size == 0:
        return True
    return all(hi-lo <= 2 for lo, hi, _, _ in (cv2.minMaxLoc(c) for c in cv2.split(frame)))


class LiteSceneModel:
    def __init__(self, assets):
        from ai_edge_litert.interpreter import Interpreter
        self.assets = Path(assets)
        self.interpreter_type = Interpreter
        self._slots = {}
        with np.load(self.assets / SCENE_WEIGHTS, allow_pickle=False) as head:
            self.mean, self.scale, self.weights, self.bias, self.group = (
                head[k] for k in ("mean", "scale", "weights", "bias", "group"))
            self.threshold = float(head["threshold"])
        if not (self.mean.shape == self.scale.shape == (1280,) and self.weights.shape == (1280,9)
                and self.bias.shape == self.group.shape == (9,) and set(self.group.tolist()) == {0, 1, 2}
                and (self.scale > 0).all()
                and all(np.isfinite(p).all() for p in (self.mean, self.scale, self.weights, self.bias))
                and 0 < self.threshold < 1):
            raise ValueError("Invalid scene model")

    def _encoder(self, batch_size):
        if batch_size not in (1, 2):
            raise ValueError("Expected one or two scene regions")
        if batch_size not in self._slots:
            i = self.interpreter_type(model_path=str(self.assets / BACKBONE), num_threads=1)
            d = i.get_input_details()[0]
            if d["shape_signature"].tolist()!=[-1,224,224,3] or d["dtype"]!=np.float32:
                raise ValueError("Unexpected scene model input")
            if batch_size != 1:
                i.resize_tensor_input(d["index"], [batch_size,224,224,3], strict=True)
            i.allocate_tensors()
            y = i.get_output_details()[0]
            if y["shape"].tolist()!=[batch_size,1280] or y["dtype"]!=np.float32:
                raise ValueError("Unexpected scene model output")
            self._slots[batch_size]=(i,d["index"],y["index"])
        return self._slots[batch_size]

    def predict_frames(self, frames):
        if len(frames) not in (1,2):
            raise ValueError("Expected one or two scene regions")
        valid = [(j,f) for j,f in enumerate(frames) if not no_visual_detail(f)]
        estimates = [None] * len(frames)
        if not valid:
            return estimates
        i, x_index, y_index = self._encoder(len(valid))
        i.set_tensor(x_index,np.stack([scene_input(f) for _,f in valid]))
        i.invoke()
        feats=i.get_tensor(y_index)
        x=np.clip((feats-self.mean)/self.scale,-8,8)
        logits=x@self.weights+self.bias
        proba=np.exp(logits-logits.max(axis=1,keepdims=True))
        proba/=proba.sum(axis=1,keepdims=True)
        for (j,_),row in zip(valid,proba):
            estimates[j]=scene_estimate([float(row[self.group==k].sum()) for k in range(3)],self.threshold)
        return estimates
