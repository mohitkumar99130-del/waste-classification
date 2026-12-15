# Local semantic segmentation experiment

This branch applies a three-class encoder/decoder to the multiple-items detector slot. The standard service continues to load the reviewed YOLO checkpoint. Only the experiment launcher overrides that slot. Both variants use the same FastAPI app, decoder, object mode, lock, quality checks and response construction. Start the experiment with the module command below. The baseline app and Single item implementation have no source changes.

## Data and targets

Florian Wolling and Gabor Pal, TU Wien, *Image Dataset of Domestic Organic Waste and Non-Organic Contaminants for Classification and Segmentation*, DOI 10.48436/27k90-dvw73, CC BY 4.0. The research repository's API lists cc-by-4.0. Mask palette comes from the archived labelmap.csv as verified in the parent review. Organic and contaminant are mutually exclusive visible pixel labels. The household liner is background. Covered objects provide no observable pixel target. Downsizing uses area interpolation on photos and nearest neighbor on masks. Images, cropped regions and diagnostic renderings derived from this source retain attribution. No TACO pixels or pretrained encoder weights were used in training. The shipped comparator is the user's existing checkpoint.

The seven non-waste photos and textures are from scikit-image v0.25.2. Per-file origin, attribution, license and digest are in controls.json. Verify the individual notices in https://github.com/scikit-image/scikit-image/blob/v0.25.2/skimage/data/_fetchers.py. These controls are evaluation-only. A negative response means mixed waste was unconfirmed.

January/February are training months, excluding all four dates in the safe-rescan document. March IDs in the parent manifest and deduplicated photos from the four excluded dates provide development diagnostics. The supplemental results cannot identify which timestamp was used by the earlier four-photo test. For the training correction, the fresh March set uses previously unused dates; code screens all additional candidates against earlier photos and each other before scoring. All field images come from the same family. No April pixels, independent test pixels or human field trials were used.

## Reproduce

From repository root on Linux x86-64 with Python 3.12, uv and curl:

```bash
uv sync --frozen
uv run --frozen python -m unittest discover -s tests -v
DATA=/tmp/ecovision-material-masks
RUN=experiments/material_masks/results
uv run --frozen python -m experiments.material_masks.data "$DATA"
uv run --frozen python -m experiments.material_masks.controls "$DATA"
uv run --frozen python -m experiments.material_masks.fresh "$DATA"
for variant in shipped 384 768; do
  uv run --frozen python -m experiments.material_masks.evaluate "$DATA" "$variant"
done
uv run --frozen python -m experiments.material_masks.summary
uv run --frozen python -m experiments.material_masks.diagnose "$DATA"
uv run --frozen python -m experiments.material_masks.train "$DATA" "$RUN/targeted" --targeted
for variant in shipped targeted; do
  uv run --frozen python -m experiments.material_masks.evaluate "$DATA" "$variant" --followup
done
uv run --frozen python -m experiments.material_masks.compare
```

The uniform-sampling checkpoint is included. The targeted training command above must finish locally to produce the second checkpoint. The original executor disconnected before that fit or its follow-up scoring could be verified. Evaluation rewrites result JSON files. To retrain separately into temporary directories:

```bash
uv run --frozen python -m experiments.material_masks.train "$DATA" /tmp/material-uniform-fit
uv run --frozen python -m experiments.material_masks.train "$DATA" /tmp/material-targeted-fit --targeted
```

To run the opt-in local preview on port 8765:

```bash
uv run --frozen python -m experiments.material_masks.serve targeted --port 8765
```

POST the normal JSON body with mode set to objects and a base64-encoded image to http://127.0.0.1:8765/detect. In candidate responses evidence_png is a base64 PNG in model-plane coordinates. Values 0, 1 and 2 denote unconfirmed/background, accepted Bio and accepted Non-Bio support. Boxes are in input display coordinates. The model's softmax is an uncalibrated score.

## Measurement details

The client pre-encodes each image once as JPEG quality 80. Each variant receives identical bytes and order. A fresh local server is started for each pass; first-request latency includes lazy model load, but excludes interpreter startup. Later HTTP timings include transport over loopback, server decode, model, decision logic and response serialization, including the segmentation PNG in experimental responses. These are diagnostic development-host measurements. No browser or production network was timed. All variants use one inference thread. The mask model is trained from scratch on CPU with 3 threads; model.py and train.py contain the architecture and loss.

Each example JSON preserves its input hash, truth bucket, API response, pixel-grounded region overlaps and elapsed time. Small-region recovery uses class-correct IoU >=0.25 with the ground-truth component, not overlap of two bounding boxes. Historical references originate from native masks in the parent audit. Mapping their boxes back to components on a resized mask can fail when components disappear or merge. Report matched and unmatched counts separately. Opaque material labels on non-waste controls are false detections even if the mixed alert is negative.
