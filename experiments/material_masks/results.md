# Completed targeted fit

All 1,200 updates completed. The alert thresholds stayed fixed. On 43 paired API requests, YOLO confirmed 0/24 mixed scenes and the targeted candidate confirmed 21/24. Both materials had class-correct localized support at IoU >=0.25 in 7/21 of those alerts. Only the fresh March subset was previously unused for diagnosis; it had 10 mixed images and one organic-only image from the same household. The candidate alerted on all 11, with both materials localized on four. Across all splits it falsely alerted on 4/9 organic-only piles, 0/1 contaminant-only pile, 0/2 empty liners and 0/7 non-waste controls. It emitted a material region on all seven non-waste controls. Small Bio recovery stayed at 0/42. The experimental checkpoint fails the false-alert and small-object gates.

Warm loopback HTTP p50/p95 in milliseconds: shipped 405/1011; targeted 404/910. Separate CPU forward-only pass: shipped 408/1119; targeted 619/1119. The runs were timed separately under variable host load. No speed improvement is established. April and independent tests remain unopened. Single item code and weights are unchanged. One Single control matched; a full Single regression benchmark was not repeated.

See results/comparison.json, forward-timing.json and both followup JSON files for exact timings, hashes and per-example evidence.

## Earlier uniform-sampling experiment

# Verified comparison and handoff

The three matched runs posted identical JPEG bytes to the actual FastAPI /detect route on loopback. They covered 18 March development images, seven deduplicated mixed images from the four supplemental dates, and seven licensed non-waste controls. There is one household. Training used 31 images from 26 earlier dates.

| Measure | Shipped YOLOv8n | Mask model at 384 | Mask model at 768 |
|---|---:|---:|---:|
| True alerts, original March scenes | 0/7 | 0/7 | 0/7 |
| True alerts, supplemental dates | 0/7 | 0/7 | 0/7 |
| False alerts, empty liners | 0/2 | 0/2 | 0/2 |
| False alerts, Bio-only piles | 0/8 | 0/8 | 0/8 |
| False alerts, Non-Bio-only pile | 0/1 | 0/1 | 0/1 |
| False alerts, non-waste | 0/7 | 0/7 | 0/7 |
| March small Bio components recovered | 0/25 | 0/25 | 0/25 |
| Recovered historical Bio misses among 21 linkable references | 0/21 | 2/21 | 1/21 |
| First loopback HTTP request, ms | 2322 | 320 | 1212 |
| Warm loopback HTTP p50 / p95, ms | 517 / 690 | 96 / 234 | 562 / 2378 |

Both mask settings failed the frozen development gate. The other 25 of the original 46 missing proposals could not be matched reliably to components after resizing. Thirteen of the 25 March small Bio regions contain fewer than 125 pixels. At 768 x 432, the accepted-component floor is approximately 498 pixels, so even perfect containment in a minimum-sized accepted mask yields IoU below 0.25 for those thirteen. Higher resolution did not solve this geometry issue.

The 107,627-parameter dense model emitted Bio regions but no accepted contaminant regions. At 768, it assigned the correct argmax class to 298,063 of 541,383 annotated March contaminant pixels. Only 889 of those correctly classified pixels reached the frozen 0.75 pixel cutoff. None of the correctly classified contaminant training pixels reached it. On non-waste controls, 768 returned Bio regions on the astronaut, camera, coffee and grass images. A zero false mixed count conceals these partial false detections.

The targeted-crop follow-up preserves every alert threshold and adds contaminant-centered crops and a longer training budget. At the earlier handoff the last observed update was 850 of 1,200. The local CPU executor went offline before the final checkpoint or fresh-session results could be verified. Fresh March IDs and duplicate checks are recorded. The completed rerun is documented above. April and independent test photos stayed closed. The available household cannot establish field reliability.

The standard API, Single item path, weights and UI have no source changes. A Single control gave identical responses through the three completed experiment servers. A full Single regression replay and production or browser latency were not measured. Nineteen tests passed locally. The per-example JSON files contain hash-matched requests, typed regions, operating boxes or masks, ground-truth overlap and HTTP elapsed time. The mixed status is unconfirmed when evidence is insufficient. No weights were promoted.
