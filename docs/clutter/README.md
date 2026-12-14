# Clutter detector review

Review base is 6dbf8273c20efa17948900d41f92d502199abd57. Two five-epoch detector pilots failed on March development photos. April is reserved by filename only. There is no independent field test. The candidate weights are experimental and are never loaded by the normal service. See EcoVision-review.pdf, gates.json and the example-level JSON files in this directory.

## Reproduce

Run from repository root on Linux x86-64 with Python 3.12 and uv. Use a fresh output directory for each run. The TU Wien archive is 5.1 GiB. All commands are for local evaluation.

```bash
uv sync --frozen
uv run --frozen python -m unittest discover -s tests -v
mkdir -p /tmp/eco-replay
cd /tmp/eco-replay
curl -fL 'https://researchdata.tuwien.at/records/27k90-dvw73/files/TUW_2024-SmartTrashCan_Organic_Waste_Dataset.zip' -o tu.zip
echo 'a7bbbd61e899ede1123caa064d41fb89  tu.zip' | md5sum -c -
curl -fL https://huggingface.co/Ultralytics/YOLO11/resolve/main/yolo11n.pt -o yolo11n.pt
echo '0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1  yolo11n.pt' | sha256sum -c -
curl -fL https://raw.githubusercontent.com/garythung/trashnet/master/data/dataset-resized.zip -o trash.zip
cd -
uv run --frozen python scripts/clutter/prepare.py /tmp/eco-replay/tu.zip /tmp/eco-replay/data
cmp docs/clutter/manifest.json /tmp/eco-replay/data/manifest.json
uv run --frozen python scripts/clutter/train.py /tmp/eco-replay/data/data.yaml /tmp/eco-replay/runs yolov8n.pt /tmp/eco-replay/yolo11n.pt
for model in yolov8n yolo11n; do
  uv run --frozen python scripts/clutter/score.py "/tmp/eco-replay/runs/$model/weights/last.pt" /tmp/eco-replay/data "/tmp/eco-replay/$model.json"
done
uv run --frozen python scripts/clutter/score.py waste-v2.pt /tmp/eco-replay/data /tmp/eco-replay/shipped.json
uv run --frozen python scripts/clutter/diagnose.py /tmp/eco-replay/shipped.json /tmp/eco-replay/failures.json
git worktree add --detach /tmp/eco-replay/parent 6dbf8273c20efa17948900d41f92d502199abd57
uv run --frozen python scripts/clutter/single.py /tmp/eco-replay/parent /tmp/eco-replay/trash.zip /tmp/eco-replay/parent.json
uv run --frozen python scripts/clutter/single.py . /tmp/eco-replay/trash.zip /tmp/eco-replay/preview.json
uv run --frozen python scripts/clutter/controls.py /tmp/eco-replay/controls.json
photo=$(find /tmp/eco-replay/data/images/val -name '2024-03-27*' -print -quit)
uv run --frozen python scripts/clutter/timing.py "$photo" single
uv run --frozen python scripts/clutter/timing.py "$photo" objects
for model in yolov8n yolo11n; do
  mkdir -p "/tmp/eco-replay/assets/$model"
  ln -sf "$PWD/model-v2.json" "/tmp/eco-replay/assets/$model/model-v2.json"
  ln -sf "/tmp/eco-replay/runs/$model/weights/last.pt" "/tmp/eco-replay/assets/$model/waste-v2.pt"
  ECOVISION_ASSET_DIR="/tmp/eco-replay/assets/$model" uv run --frozen python scripts/clutter/timing.py "$photo" objects
done
```

Per-image object files contain ordered original display-pixel xyxy coordinates, operating predictions, and low-confidence post-NMS predictions at 512 input size. Truth rows start with class index; prediction rows end with confidence and class index. IDs 0/1/2 denote Bio/Non-Bio/Unknown. AP uses 101 recall points and a 60-box cap. TU boxes are connected semantic regions; they can merge or fragment objects. Examples are retrievable by the original archive path and checked by SHA-256. Images and masks are credited to Florian Wolling and Gabor Pal, TU Wien, CC BY 4.0, DOI 10.48436/27k90-dvw73. Derived boxes, resizing and annotated excerpts are modifications.

The fixed seed and archived hyperparameters specify the experiment. Checkpoint serialization metadata and hardware can affect byte identity on retraining. Compare predictions and metrics as well as hashes. Fields with zero class support have undefined AP/recall. The scorer records zero operating precision for a supported class with no predictions; mathematically precision is undefined in that case.
