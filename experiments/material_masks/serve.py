"""Local experiment entry point, serving the unmodified FastAPI application."""

import argparse
from pathlib import Path
import torch
import uvicorn
import api
from .model import MaskDetector


class LazyMasks:
    def __init__(self, path, edge):
        self.path = path
        self.edge = edge
        self.detector = None

    def predict(self, frame):
        if self.detector is None:
            self.detector = MaskDetector(self.path, self.edge)
        return self.detector.predict(frame)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("variant", choices=["shipped", "384", "768", "targeted"])
    p.add_argument("--port", type=int, default=8765)
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.variant != "shipped":
        corrected = args.variant == "targeted"
        file = "targeted/material.pt" if corrected else "material.pt"
        api.engine.detector = LazyMasks(
            Path(__file__).parent / "results" / file,
            768 if corrected else int(args.variant),
        )
    uvicorn.run(api.app, host="127.0.0.1", port=args.port, log_level="error")
