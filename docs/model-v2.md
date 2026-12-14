# EcoVision v2: release and quality limits

## What failed in v1

- The general-purpose COCO detector missed many waste objects and also proposed unrelated objects. For 153/240 RealWaste frames, no crop reached classification.
- The crop head forced a 36-label decision. Only 17 labels were assigned an actual waste group; 19 became Unknown. Scores were presented without an explicit abstention rule.
- The alert combined two label sets without checking whether the boxes represented distinct objects.
- The active browser application could scan a live camera but could not submit an existing photo. The archived OpenCV and Flask scripts use workstation-specific camera/model paths; those routes are not shipped with the v2 service.

## What v2 does

- Single-item mode uses the original frozen MobileNetV2 feature extractor with a new, class-balanced logistic head trained on 2,115 RealWaste images. It sums nine material probabilities into three groups and can abstain. The decision threshold was picked on 405 validation photos, not the locked test. Its estimate applies to the whole frame and cannot fabricate a bounding box.
- Guided mode uses the same head in one batch for two separate halves. Put one item on each side of the center line. It raises an alert only when the left and right estimates are confident and opposite.
- Multiple-item mode uses a YOLOv8n detector fine-tuned on 303 TACO scenes for Bio, Non-Bio and Unknown, with 39 images for validation. Thresholds and resize settings were selected on validation. Conflicting overlapping boxes are suppressed, and an alert requires spatially distinct detections. This unrestricted alert is experimental.
- The API validates image type, encoded payload and dimensions before inference; model is versioned and media errors do not leak internal exception strings. It processes bytes in memory and never downloads models in a request. Frontend offers camera and file input, distinct terms for whole-frame estimates and detections, and labeled demo data.

## Matched retest before publication

| Test | Previous release | v2 |
|---|---:|---:|
| Single item, identical JPEG preprocessing, prior 240 RealWaste photos | 43/240 (17.9%) | 203/240 (84.6%); 34 abstentions |
| Waste localization, class-agnostic AP50, same 123 TACO scenes | 18.43 | 43.10 |
| Waste localization, operating-point recall at IoU ≥0.50 | 39/356 (11.0%) | 118/356 (33.1%) |
| Typed localization AP50 averaged over both coarse groups | 3.54 | 17.24 |
| Unrestricted mixed alerts, natural annotated scenes | 2/35 | 0/35; not suitable for trusted mixed alerts |
| Mixed alerts, 36 of 72 controlled composites were truly mixed | 1/36 original full-frame baseline | 22/36 in **guided side-by-side** mode; one false alert on 36 same-group composites |

The v2 single-item mode was also tried on the source JPEGs (211/240, 87.9%). The comparison above uses the stricter identical quality-80 JPEG preparation for both systems, so 84.6% is the comparable number. This is not 36-class accuracy, and guided results cannot be generalized to cluttered scenes. The full-frame unrestricted alert regressed on the natural sample: prefer guided mode for two items and don't rely on an unrestricted negative alert.

Benchmark files and the 144 source photos used to make earlier composites were excluded from scene training; near-duplicate scene candidates were screened with grayscale DCT perceptual hashes. TACO train/validation excluded all 123 earlier test image IDs. Public data split identity does not guarantee independence at the level of repeated scenes or unrelated production devices. Full metrics are in [benchmark-v2.json](benchmark-v2.json); production networks and mobile-device latency were not benchmarked.

## Sources and artifacts

- [RealWaste](https://archive.ics.uci.edu/dataset/908/realwaste), DOI 10.24432/C5SS4G, for the frame classifier.
- [TACO](https://github.com/pedropro/TACO), DOI 10.48550/arXiv.2003.06975, for the object detector. No source images are bundled.
- The detector is derived from the original project's Ultralytics YOLOv8n checkpoint. Its recorded upstream checkpoint license is AGPL-3.0. The MobileNetV2 feature extractor comes from the existing repository H5.
- Relevant active code: `api.py`, `waste_engine.py`, `decision.py`, `frontend/src/App.jsx`, `scripts/`, and `tests/`. The scene threshold and head load from `scene-head.npz`; object thresholds and image size are in `model-v2.json`.
