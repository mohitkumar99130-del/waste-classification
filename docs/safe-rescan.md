# EcoVision: safe rescan for cluttered photos

Multiple-items and guided scans now show **Mixed waste not confirmed** when the API does not confirm mixed waste. The multiple-items UI withholds category cards and partial boxes in this state so a partial detection is not read as a verdict on the whole pile. Guided slot estimates remain visible and labeled as estimates. The rescan action clears the old photo or stops the live stream, then switches to and focuses Single item mode. Confirmed positive and demo results are presented separately.

No weights, thresholds, model API, or inference paths changed in this update. The branch starts from the isolated WebP preview.

## Validation

- Four frontend logic tests: `cd frontend && node --test`.
- Existing backend regression suite: `python -m unittest discover -s tests -v`. Frontend static checks: `npm run lint && npm run build` in `frontend`.
- Local Chromium at 390×844 against the real API: uploaded four labeled mixed development photos from the [TU Wien dataset](https://doi.org/10.48436/27k90-dvw73) from one household (January 18, 19, 25 and February 5, 2024); the detector confirmed none (0/4), and the UI showed the rescan path for all four (4/4). Also exercised a new Single item upload via the rescan action, a controlled guided positive and the demo label.
- This is a product fallback, not evidence of better detection or production readiness. Use an independent, household-separated test set to evaluate any candidate model before release. Do not count an unconfirmed scan as a correct negative.
