# EcoVision v2.1: efficient inference and safer image handling

This release changes the scene runtime, not the trained scene weights or the three-class object detector. It is a decision-support prototype, not a professional compliance or hazardous waste classifier.

## Changes

- Replace the TensorFlow runtime and H5 scene encoder with the original float32 MobileNetV2 encoder and global pooling exported to LiteRT. The nine-material logistic head, group mapping, training data, and 0.63 group threshold are unchanged. The H5 remains in Git history/source for reproducible export but is not bundled in the function. The separately trained MobileNetV3 Small alternative was not selected: lower known-group validation accuracy despite being quicker.
- Abstain without running a model when every channel has at most two code values of total range; in Guided mode, apply the same check separately to each side. An optional `quality: "no_visual_detail"` reason is returned for an entirely blank input.
- Cap actual request body bytes in ASGI, preserve CORS on rejected requests, omit input strings from validation errors, verify declared media format, reject animated input and respect transparent pixels with a black JPEG-equivalent matte.
- Start camera attempts without a fixed first-frame pause, back off retries, avoid sending background-tab frames while hidden, and stop disconnected tracks. Photo previews use the same encoded pixels submitted to the detector. The UI does not take the lack of a mixed alert as a clean bin.
- The unrestricted object detector is unchanged. A separate experimental hand-selected crop design was not promoted.

## Gate outcomes (local CPU)

| Evaluation | v2 baseline | v2.1 candidate |
|---|---:|---:|
| RealWaste matched known-group accuracy, 240 | 203/240 | 203/240 |
| Same-set warm API-handler p50 / p95 | 18.53 / 23.95 ms | 8.97 / 12.05 ms |
| Additional known RealWaste examples | 122/140 | 122/140 |
| Same-source ambiguous RealWaste images assigned a known group | 7/40 | 7/40 |
| TrashNet known groups, external proxy test | 95/120 | 95/120 |
| TrashNet residual trash assigned a known group | 20/24 | 20/24 |
| Guided controlled mixed alerts | 22/36 true; 1/36 false | 22/36 true; 1/36 false |
| Synthetic no-item images assigned a known group | 8/10 | 1/10 |

See the [benchmark summary](benchmark-v2-1.json). The latency test excludes frontend and network. Separate Playwright tests used a simulated camera and a mocked response for time to first request. Synthetic flat inputs are not a claim that arbitrary non-waste objects, gradients, dark scenes or hazardous items are reliably rejected. The 180-image RealWaste split is newly held-out within the same dataset, not independent field data.
