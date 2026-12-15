"""Screen sessions before fitting. Save only the fixed last checkpoint."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F
from .model import MaterialNet, resize


def material(mask):
    out = np.zeros(mask.shape[:2], np.uint8)
    for ci, bgr in enumerate(((112, 224, 131), (94, 53, 255)), 1):
        out[np.all(mask == bgr, axis=2)] = ci
    return out


def read(data, row, kind):
    frame = cv2.imread(str(data / kind / (Path(row["path"]).stem + ".png")))
    if frame is None:
        raise FileNotFoundError(row["path"])
    return frame


def screen(data):
    rows = json.loads((data / "rows.json").read_text())
    order = {"train": 0, "val": 1, "extra": 2}
    rows.sort(key=lambda r: (order[r["split"]], r["path"]))
    kept = []
    for row in rows:
        image = read(data, row, "images")
        g = cv2.cvtColor(cv2.resize(image, (32, 32)), cv2.COLOR_BGR2GRAY)
        low = cv2.dct(g.astype(np.float32))[:8, :8].ravel()[1:]
        bits = low > np.median(low)
        row["fingerprint"] = np.packbits(bits).tobytes().hex()
        row["prepared_image_sha256"] = hashlib.sha256(image.tobytes()).hexdigest()
        for other, b in kept:
            if np.count_nonzero(bits != b) <= 4:
                row["duplicate_of"] = other
                break
        else:
            kept.append((row["path"], bits))
    return rows


def train(data, out, targeted=False):
    torch.set_num_threads(3)
    torch.manual_seed(143)
    rng = np.random.default_rng(143)
    rows = screen(data)
    out.mkdir(parents=True, exist_ok=True)
    (out / "split.json").write_text(json.dumps(rows, indent=2) + "\n")
    cache = []
    for r in rows:
        if r["split"] == "train" and "duplicate_of" not in r:
            frame = read(data, r, "images")
            target = material(read(data, r, "masks"))
            cache.append(
                [
                    (resize(frame, e), resize(target, e, cv2.INTER_NEAREST))
                    for e in (320, 512, 768)
                ]
            )
    anchors = {ci: [] for ci in (1, 2)}
    if targeted:
        for levels in cache:
            for ci in (1, 2):
                if all(np.any(m == ci) for _, m in levels):
                    anchors[ci].append(levels)
    steps = 1200 if targeted else 450
    net = MaterialNet().train()
    opt = torch.optim.AdamW(net.parameters(), lr=0.0015)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00015)
    weights = torch.tensor([0.35, 1.0, 1.6])
    resume = out / "targeted-resume.pt"
    start = 0
    if targeted and resume.exists():
        state = torch.load(resume, map_location="cpu", weights_only=True)
        if state["rows"] != rows:
            raise ValueError("Training manifest changed since checkpoint")
        net.load_state_dict(state["net"])
        opt.load_state_dict(state["opt"])
        schedule.load_state_dict(state["schedule"])
        rng.bit_generator.state = state["rng"]
        torch.set_rng_state(state["torch_rng"])
        start = state["step"]
    for step in range(start, steps):
        images = []
        targets = []
        for _ in range(4):
            ci = int(rng.choice([0, 1, 2], p=[0.25, 0.25, 0.5])) if targeted else 0
            pool = anchors[ci] if ci else cache
            img, mask = pool[rng.integers(len(pool))][rng.integers(3)]
            h, w = mask.shape
            if min(h, w) < 192:
                dy, dx = max(192 - h, 0), max(192 - w, 0)
                img = cv2.copyMakeBorder(img, 0, dy, 0, dx, cv2.BORDER_REPLICATE)
                mask = cv2.copyMakeBorder(mask, 0, dy, 0, dx, cv2.BORDER_REPLICATE)
                h, w = mask.shape
            y, x = rng.integers(h - 191), rng.integers(w - 191)
            if ci:
                indices = np.flatnonzero(mask == ci)
                cy, cx = divmod(int(rng.choice(indices)), w)
                y = int(np.clip(cy - 96, 0, h - 192))
                x = int(np.clip(cx - 96, 0, w - 192))
            img = img[y : y + 192, x : x + 192]
            mask = mask[y : y + 192, x : x + 192]
            if rng.random() < 0.5:
                img, mask = img[:, ::-1], mask[:, ::-1]
            img = np.clip(
                img.astype(np.float32)
                * rng.uniform(0.8, 1.2)
                * rng.uniform(0.90, 1.10, (1, 1, 3))
                + rng.uniform(-12, 12),
                0,
                255,
            )
            images.append(img.transpose(2, 0, 1))
            targets.append(mask)
        x = torch.from_numpy(np.stack(images)).float() / 255
        y = torch.from_numpy(np.stack(targets)).long()
        logits = net(x)
        p = logits.softmax(1)[:, 1:]
        target = F.one_hot(y, 3).permute(0, 3, 1, 2)[:, 1:]
        axes = (0, 2, 3)
        dice = (2 * (p * target).sum(axes) + 1) / (p.sum(axes) + target.sum(axes) + 1)
        loss = F.cross_entropy(logits, y, weight=weights) + 0.5 * (1 - dice.mean())
        opt.zero_grad()
        loss.backward()
        opt.step()
        schedule.step()
        if (step + 1) % 50 == 0:
            if targeted:
                partial = resume.with_suffix(".partial")
                torch.save(dict(rows=rows, net=net.state_dict(), opt=opt.state_dict(),
                                schedule=schedule.state_dict(), rng=rng.bit_generator.state,
                                torch_rng=torch.get_rng_state(), step=step+1), partial)
                partial.replace(resume)
            print(step + 1, float(loss.detach()), flush=True)
    torch.save(net.eval().state_dict(), out / "material.pt")
    if targeted:
        resume.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--targeted", action="store_true")
    args = parser.parse_args()
    train(args.data, args.output, args.targeted)
