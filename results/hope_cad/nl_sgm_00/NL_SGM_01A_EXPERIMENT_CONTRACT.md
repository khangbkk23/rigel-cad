# NL-SGM-01A — Support-Scorer and Compression Oracle Feasibility (execution contract, PROPOSED)

Status: **PROPOSED — not authorised, not started.** Prepared by NL-SGM-00. Starting it requires an explicit owner
decision, a new task file `protocols/task_nl_sgm_01a.md`, and a create-exclusive lock before any arm runs.

## 1. Question
Under one frozen encoder and one frozen support-native scorer, on the 15-category MVTec normal stream:
1. how much of the gap between a bounded support memory and the full lawful normal support is **selection** (H1),
   **compression** (H2), **consolidation drift** (H3) and **cross-category masking** (H4, normal side only);
2. whether conventional per-row **product quantisation** at matched bytes buys enough extra rows to cut selection error
   (the compression headroom NSGC would need); and
3. whether a shared codebook creates a **consolidation problem** (fixed codebook inadequate, refit drifts old support,
   append-only does not solve it). Only (3) can justify a Nested Learning (NL) mechanism later.

No learning, no anomaly label, no mask, no MVTec test image, no VisA image.

## 2. Frozen inputs (verified by NL-SGM-00)
| item | value |
|---|---|
| encoder | ViT-B/8 augreg in21k, sha `755e9f5f…`, layer 9 (blocks[8]) pre-norm, CLS dropped, 784×768 FP32, no normalisation |
| features | `results/hope_cad/calm02/features/mvtec/{task}_train.pt`; MANIFEST verified 30/30 (`results/hope_cad/nl_sgm_00/CACHE_HASH_CHECK.json`) |
| scorer | **SC-SN-01** (`SCORER_CONTRACTS.json`): global exact FP64 1-NN Euclidean; 28²→native bilinear; image = max patch (Eq. 9 secondary) |
| stream | `exps/khang/calm02/data.MVTEC_ORDER`; writers = R15 identities (sha `2fa385fe…`, n=3,099) minus probes → 2,919; sorted paths; one image per update |
| probes | 12 per category = 180 R15 identities with smallest sha256(`NL-SGM-01A/probe/v1|`+relative_path); never written anywhere |
| budgets | B1 = 7,680,000 B (primary); B2 = 30,720,000 B (A8 only); byte convention = CALM/CADIC (derived graphs, serial ids uncharged; stated per arm) |
| seeds | deterministic arms; R4 uses 3 geometry-only partition draws; PQ k-means seed 20261106, k-means++ init, 25 iterations, fixed sample of 200,000 patches per fit |

## 3. Arms (see `MATCHED_CONTROL_MATRIX.csv` for the full table)
**Stage A — scorer feasibility (lossless storage).** A0 full-support oracle; A1 category-oracle (H4 diagnostic);
A2 CADIC-compatible FP32; A3 stream-greedy FP32; A4 equal-quota CADIC FP32; A5 spatial 4×4 partition (AD-02 S4);
A6 balanced random partition (AD-02 R4, 3 draws); A7 fixed-rule boundary FPS consolidation; A8 CADIC at B2;
A9 CALM-L1 (UINT8; strongest existing online selector); A10 the A-winner under the 49-bin scorer (diagnostic).
**Stage-A winner X** = the B1 FP32 arm among A2–A7 with the lowest macro (over categories) mean probe `E_sel` at the
final boundary; ties (<1% relative) broken by lower worst-category `E_sel`. Normal-only, preregistered.

**Stage B — selection vs compression (rule X fixed).** B1 X/FP32; B2 same identities UINT8; B3 same identities PQ
(fixed codebook, M=96, K=256); B4 X re-run at matched bytes in UINT8; B5 X at matched bytes in PQ with a codebook fit
on task-1 writers and frozen; B6 same with a boundary k-means refit on decoded stored rows ∪ new-task sample, old codes
re-encoded from their decoded vectors (transport); B7 same with append-only per-task FP16 codebooks; B8 random UINT8.
PQ rows at B1: (7,680,000 − 786,432)/96 = 71,808 (B5, B6); B7: 18,560. Selection runs on decoded rows (what scoring sees).

**Stage C — NOT part of 01A.** Listed only so 01A collects what C would need.

## 4. Endpoints (normal-only; per boundary, per acquired category, macro and worst category)
Exact NN distance distortion (`E_sel`, `E_q`, `E_tot`, `E_drift`; mean/p95/max/relative); image-max score distortion,
Spearman and top-1%/5% patch precision vs A0; NN identity recall (subset arms); rare-mode coverage; 7×7 spatial
occupancy and evenness; false-support fraction and gap-probe acceptance; historical decoded-support drift per stored
row; cross-task normal-score change `Δ_c(k)`; category-oracle gap `G_mask` and owner-switch rate; persistent bytes by
component; update time per image and per boundary; inference latency per image (median, p95); peak RAM and VRAM.
Uncertainty: category-stratified whole-image paired bootstrap over probes, 2,000 replicates, seed 20261106.

## 5. Decision rules (frozen at lock; defaults from `HEADROOM_DECOMPOSITION_PLAN.md`)
- `SGM01A_SCORER_FEASIBLE`: all arms reproducible (re-run of A2 bitwise or ≤1e-6), CPU/accelerator parity reported,
  no non-finite value, latency recorded. Otherwise `SGM01A_BLOCKED`.
- `COMPRESSION_HEADROOM`: best PQ arm cuts macro mean `E_tot` ≥ 25% vs best of B1/B4, CI excludes 0, no category
  worsens by >10%, false-support/rare-mode screens not worse than B1. Else `NO_COMPRESSION_HEADROOM`.
- `CONSOLIDATION_PROBLEM_PRESENT` (only if COMPRESSION_HEADROOM): B5 late-category excess ≥ 15% above B6;
  B6 old-category drift p95 > B5 quantisation p95; B7 not matching B6 on both. Else `CONVENTIONAL_PQ_SUFFICIENT`.
- `H4_DOMINANT` flag as in the plan.
- Final 01A labels: `PROCEED_TO_STAGE_C_PROPOSAL` (both PASS), `CONVENTIONAL_PQ_SUFFICIENT`, `NO_COMPRESSION_HEADROOM`,
  `SGM01A_BLOCKED`. None of them is an anomaly-detection claim.

## 6. Integrity
Lock (create-exclusive) before any arm: sources, probe list, writer list, cache MANIFEST sha, thresholds, seeds.
Normal-only guard: any path containing `/test/` or `ground_truth` raises. Probes are asserted absent from every bank,
codebook sample and buffer. Causality test: poisoning future-task features must not change any state before that task.
Byte ledger test: serialised state bytes equal the formula per arm. Historical artifacts read-only.

## 7. Resource plan (estimates, not measurements)
| item | estimate |
|---|---|
| A0 oracle probe scoring | Σ_k (k+1)·12·784 queries against up to 2.29 M rows ≈ 2.7×10¹⁵ FLOP: ≈ 3–10 h CPU (12 cores, chunked from mmap) or ≈ 0.1–0.3 GPU-h on the RTX 4050 |
| online arms A2–A9 (2,500–9,684 rows) | ≈ 0.2–1 h each on CPU; CALM-L1 measured 1,570 s with a CUDA cache |
| PQ arms B5/B6 (71,808 rows) | selection ≈ 2.5×10¹⁴ FLOP each: ≈ 0.5–1.5 h CPU; k-means fits seconds–minutes |
| total | ≈ 8–16 CPU-h, or ≈ 1–2 GPU-h plus CPU, if the owner authorises CUDA |
| peak RAM | < 6 GB (one category file ≤ 941 MB mmap + chunked oracle blocks); machine has 11 GB |
| disk | ≈ 0.2 GB (probe patch scores per arm × boundary) |
Smallest useful subset if budget is tight: Stage A on A0/A1/A2/A7/A9 + Stage B on B1/B4/B5/B6/B7 (≈ 5–8 CPU-h).

## 8. New code required (conventional, no learned memory)
Feature-stream adapter for existing arms; streaming exact oracle; boundary-FPS consolidation runner (reuses
`exps/khang/csg01/select.select_fps`); PQ codec with fixed / refit-with-transport / append-only codebooks; diagnostics;
tests. Estimated ≤ 1,000 lines under `exps/khang/nl_sgm_01a/`. No change to `exps/khang/calm01`, `exps/khang/csg01`, `exps/khang/task_p`.

## 9. What 01A cannot show
Native Pixel AP, Image AUROC, forgetting of defect localisation, the anomaly-side effect of H4, or any NL benefit. A
later anomaly evaluation must be separately preregistered: VisA-DEV for one-shot family selection, VisA-FINAL for
confirmation, MVTec descriptive only.
