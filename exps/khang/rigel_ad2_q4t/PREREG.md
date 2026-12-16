# RIGEL-AD2-Q4T: MVTec AD 2 submission of RIGEL-CAD with int4_triangular storage (pre-registration)

**Registered on 2026-12-12, before any Q4T map of MVTec AD 2 was generated or seen.** The owner requested the
submission on 2026-12-12. The owner uploads; the agent prepares the folder only.

## Why

Q4T (`storage='int4_triangular'`) was selected on development data and then benchmarked on the MVTec AD, VisA and MPDD
test sets, which had already been used in development. Its benchmark evidence is therefore not held out. MVTec AD 2
test_private and test_private_mixed have sealed labels, so the official server gives the first held-out evaluation of
Q4T.

## Frozen configuration (nothing below is chosen after this file)

| Item | Value |
|---|---|
| Package | `rigel_cad` 1.1.1, commit `686ccd2` (unchanged code) |
| Command | `python -m rigel_cad ad2 --data-root $MVTEC_AD2_ROOT --out results/rigel_cad/ad2_q4t --cache-dir $RIGEL_CACHE/rigel_cad --budget-mib 8 --seed 2711 --storage int4_triangular --per-stage` |
| Encoder | DINOv2 ViT-B/14 reg4, 392 px, the same cached tokens as the FP16 submission |
| Stream | 8 scenarios, alphabetical, `train/` only, one pass |
| Memory | 8 MiB, int4 keys + fp32 triangular residual statistic; consolidation k-centre, seed 2711 |
| Threshold | Per scenario, validation mean + 3 std of the scenario's validation maps at its acquisition stage (rule D-THR of the FP16 submission, unchanged) |
| Maps | Final-stage state, float16 TIFF maps and binary thresholded maps, written by `rigel_cad.ad2.write_maps` |
| Upload | At most one upload of this folder, under a name that identifies Q4T. Whatever the server returns is reported, including a result below FP16 |

## Reporting

- The FP16 numbers stay the headline unless the owner decides otherwise.
- Q4T numbers are added as a second, held-out row with this file's date.
- test_public AU-PRO and SegF1 are computed locally by the same command and reported, but they are not used to change
  anything above.
- If the server result for Q4T is below FP16, it is reported as such. No other storage format, budget, threshold rule or
  seed is submitted to recover from it.
