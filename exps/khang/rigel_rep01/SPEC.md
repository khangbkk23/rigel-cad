# RIGEL-REP-01 — pre-registration (frozen before any R1 downstream measurement)

Task: RIGEL-CAD Representation Enhancement & Nested Memory Validation (owner brief, 2026-12-01).
Branch / HEAD at registration: `dikhang_space` / `686ccd227dedfbcbbe901d9171e2c3b9de465f21`.
Baseline: RIGEL-CAD 1.1.1, `storage='int4_triangular'` (Q4T) at 8 MiB = 8,388,608 B, unchanged.
This file, `exps/khang/rigel_rep01/r1.py` and `exps/khang/rigel_rep01/run.py` are hashed into
`results/rigel_cad/rep01/LEDGER.txt` before any anomaly-labelled measurement of R1. Engineering fixes after
registration are allowed only if they do not change any registered quantity; each is logged as an amendment in the
ledger with its reason.

## 1. Source facts (read from code, not from reports)

- Encoder `rigel_cad/encoders.py::RigelDinoEncoder`: DINOv2-reg ViT-B/14 (4 registers), checkpoint
  `checkpoints/dinov2/dinov2_vitb14_reg4_pretrain.pth`, sha256 `73182a08…dba71`, strict load, 392 × 392 bilinear
  full-field resize, ImageNet normalisation, Dinomaly position-embedding arguments (offset 0.1, no antialias).
- Canonical token: `_DinoV2Reg.block_mean` = mean of the **raw outputs** (no final LayerNorm) of blocks
  `DINO_TOKEN_BLOCKS = (6, 7, 8, 9)`, **0-based** indices of `self.blocks` (12 blocks, 0…11), over all 789 tokens;
  then `g[:, 5:]` removes CLS + 4 registers (`num_prefix = 5`) → 784 = 28 × 28 patch tokens × 768;
  `RigelEncoder.tokens` = `ops.unit` (fp32 `F.normalize`) then `.half()`.
- Feature-group aggregation in the project: `exps/khang/dinomaly/encoder.py::GROUPS = ((2, 3, 4, 5), (6, 7, 8, 9))`,
  identical to the official Dinomaly configuration `exps/khang/dinomaly/official.py` (`target_layers = [2..9]`,
  `fuse_layer_encoder = [[0,1,2,3],[4,5,6,7]]`). RIGEL-CAD uses only the second group.
- Duplication check: no earlier RIGEL / NANM / G3 / CC experiment used blocks 2–5 (alone, fused or concatenated) as
  kNN-memory tokens. Earlier uses of `groups()` (cadfinal, nl_align_*, nlcad, nl_ret_00b) feed both groups to a
  Dinomaly reconstruction decoder, a different detector. `rigel_headroom_plan_00.md` lists the block band as
  "not ablated". R1 is therefore not a duplicate.

## 2. Representation R1 (fixed; no sweep)

One encoder pass through blocks 0…9 per image (same weights, same input, same batch size 8):

    g_early   = mean(raw block outputs 2, 3, 4, 5)        [B, 789, 768] fp32   (Dinomaly group 1)
    g_current = mean(raw block outputs 6, 7, 8, 9)        [B, 789, 768] fp32   (canonical; Dinomaly group 2)
    drop the 5 prefix tokens of both                       [B, 784, 768]
    z_R1 = unit(0.5 * unit(g_current) + 0.5 * unit(g_early))   in fp32,  then .half()

`unit` = `rigel_cad.ops.unit`. Same 28 × 28 grid, 768 dims, no projection, no trainable parameter, no concatenation,
identical for every dataset and task. The fusion weight 0.5 is fixed (after the outer normalisation it is equivalent
to an unweighted sum of the two unit vectors).

Choice of blocks 2–5, made before any R1 measurement: it is the earlier of the two non-overlapping middle groups of the
official Dinomaly configuration the canonical token already follows (blocks 0–1 excluded there as too close to the
patch embedding, 10–11 as too semantic); PatchCore's argument for mid-level over final features (locality, less
pre-training bias) motivates adding the earlier group rather than a later one. Indices are 0-based.

The canonical component `g_current` is recomputed in the same pass. Canonical arms use the existing locked canonical
token caches (sha-checked by the legacy loaders), not the recomputed tokens. Phase 1 check C1 bounds the difference.

## 3. Memory learner (unchanged for every arm)

Per-task 1 % greedy k-centre coreset (seeded 128-d projection), residual moment against the task's own coreset,
int4 absmax per-key fp16 scale, global greedy k-centre consolidation, fp32 upper-triangle S, shrinkage 0.5,
W = shrink(S/n)^(-1/2), energy ½ min ‖(q − m)W‖², bilinear 28 → 392, Gaussian σ 4, image score = top-1 % mean.
All via `rigel_cad` 1.1.1 functions. For R1 the per-task coresets and residual moments are recomputed from R1 tokens;
queries, keys and S of an arm always share one representation.

## 4. Arms (budget 8,388,608 B)

| Arm | Tokens | Memory | Capacity |
|---|---|---|---|
| E0 | canonical (locked caches, locked fits) | Q4T (`RigelConfig(8, storage='int4_triangular')`) | 18,672 |
| F0 | canonical | int4 fast-only (same write rule, Euclidean, no S) | 21,732 |
| E0-I | canonical | E0's keys at every stage, W = I | — (same keys) |
| E1 | R1 | Q4T | 18,672 |
| F1 | R1 | int4 fast-only | 21,732 |
| E1-I | R1 | E1's keys at every stage, W = I | — (same keys) |

E0-I is an added symmetric control (cheap) so that the same-key interaction can be computed.

Long stream (Task C, canonical only): Q4T@8, V1 fp16@8 (`storage='fp16'`, 3,925 keys), F4@8, Q4T-I.

## 5. Data and orders

MVTec AD (15), VisA (12, `split_csv/1cls.csv`), MPDD (6); `rigel_cad.data.category_split` (train sorted by path,
100 % of train images learned, canonical test order). Orders a / b / c = `exps/khang/rigel_cc01/run.py::order_of`
(asserted equal to `rigel_cad.data.stream_orders`), seeds 2711 / 2712 / 2713.
Long stream order L-a: MVTec alphabetical (15) then VisA alphabetical (12), 27 tasks, seed 2711, one shared memory, no
routing, no budget reset. Registered expansions: L-b = reverse of L-a; L-c = interleaved
(mvtec_1, visa_1, mvtec_2, visa_2, …, visa_12, mvtec_13, mvtec_14, mvtec_15).

Official test labels are used only to evaluate the fixed arms above. No parameter is chosen from them.

## 6. Metrics

Per category and stage (stage ≥ acquisition): native binned Pixel AP (8,192 bins), Image AUROC
(`rigel_cad.metrics.evaluate_category`). Stream summaries (`stream_summary`): final Pixel AP, final Image AUROC,
forgetting FM (max over earlier stages − final), acquisition AP. Paired bootstrap (2,000 image replicates,
`boot_weights`) on order-a cells. Bytes: logical per stage, persisted tensor payload, file size. Runtime: per-task
update seconds (fit + write, encoding excluded), p50 scoring latency per image, peak scoring VRAM, encoder seconds per
image (canonical vs R1, same 64 images).

Primary metric: dataset-mean final Pixel AP. Interaction (Task B):
`I_budget = (E1 − F1) − (E0 − F0)`, `I_same = (E1 − E1-I) − (E0 − E0-I)` on final Pixel AP.

## 7. Phases and gates

**Phase 1 — correctness (all must pass, else BLOCKED unless a pure engineering fix restores them):**
- C1 one-pass canonical branch equals `RigelDinoEncoder.tokens` bitwise (16 images); vs the locked canonical cache:
  max |Δ| ≤ 2.5e-4 and fraction of differing entries ≤ 1e-3.
- C2 R1 equals an independent reference (`exps/khang/dinomaly/encoder.py::DinoV2Reg.groups`, prefix sliced) bitwise
  (16 images); shapes [n, 784, 768] fp16; all finite; ‖z‖ = 1 ± 1e-3.
- C3 no prefix leakage: the extractor asserts 789 tokens and slices 5; checked in C2 against the reference.
- C4 determinism: two extractions of the same 16 images are bitwise equal.
- C5 bytes / capacity: every stage of E1 / F1 / E0 / F0 ≤ 8,388,608 B logical; persisted payload equals formula.
- C6 E1 MPDD: save after task 3 → load → continue = uninterrupted run (bitwise codes, scales, S_tri, n, energies).
- C7 canonical parity: E0 and F0 grids at a|2711 equal the locked RIGEL-CC-01 Q4T / F4 grids bitwise (all three
  datasets, checked inside Phase 2 before any R1 metric is read), and E0 metrics equal the locked CC-01 Q4T metrics.
- Normal-only diagnostics (descriptive only, never a gate): cos(g_current, g_early), per-task residual energy,
  effective rank / condition of the pooled moment, keys per task.

**Phase 2 — focused (order a, seed 2711, MVTec / VisA / MPDD, all six arms).** Screening gate P2 (Δ = E1 − E0):
1. C1–C7 pass; 2. mean over datasets ΔAP ≥ +0.0025; 3. ΔAP > 0 on ≥ 2 datasets; 4. no dataset ΔAP < −0.010;
5. no dataset ΔI-AUROC < −0.010; 6. no dataset ΔFM > +0.010. Fail → stop R1, verdict R1_REJECTED_KEEP_Q4T.

**Phase 3 — full (conditional on P2): 3 datasets × orders a/b/c × seeds 2711/2712/2713, all six arms.**
Acceptance (dataset means over 9 cells, Δ = E1 − E0):
- A1 equal-weighted mean ΔAP ≥ +0.005; A2 ΔAP > 0 on ≥ 2 datasets; A3 no dataset ΔAP < −0.005;
- A4 no dataset ΔI-AUROC < −0.005; A5 no dataset ΔFM > +0.005;
- A6 bytes ≤ 8,388,608 at every stage (logical and persisted);
- A7 runtime: E1/E0 p50 scoring latency ≤ 1.10, update seconds ≤ 1.25, peak scoring VRAM ≤ 1.10, encoder seconds per
  image R1/canonical ≤ 1.10;
- A8 all correctness checks pass; A9 consistency: ΔAP > 0 in ≥ 18 of 27 cells.
Slow-memory support (27-cell dataset means): S1 E1 − F1 > 0 in the equal-weighted mean and on ≥ 2 datasets;
S2 E1 − E1-I > 0 in the equal-weighted mean and on ≥ 2 datasets.

**Verdict rule:** unfixable correctness failure → BLOCKED. P2 fail, or any of A1–A5, A9 fails → R1_REJECTED_KEEP_Q4T.
A1–A9 pass and S1 and S2 pass → R1_PROMOTED (local optional `representation='r1'`; fp16 default, canonical
representation and both storages preserved). A1–A5, A8, A9 pass but A6/A7 or S1/S2 fails → R1_SUPPORTED_NOT_PROMOTED
(a representation result, not an NL-mechanism result if S fails). NO_NEW_MECHANISM_JUSTIFIED is reserved for a
duplicate representation (§1 rules this out).

**Task C (independent of the verdict).** L-a, seed 2711, four canonical arms; per-stage metrics for every category,
historical coverage (mean squared NN distance of a fixed seeded 2,048-token sample of each seen task's training
tokens to the current keys), keys per task (tagged replay), saturation, slow-statistic drift ‖W_l − W_{l−1}‖_F /
‖W_{l−1}‖_F, update time, latency, bytes. "Positive" = final 27-category macro Pixel AP of Q4T exceeds both F4 and
Q4T-I. If positive and the GPU budget allows, run L-b and L-c with the same arms; all orders are reported. No
parameter is changed.

## 8. Budget and stop conditions

GPU budget 14 GPU-h: extraction ≤ 1.5, Phase 1 ≤ 0.5, Phase 2 ≤ 1.5, Phase 3 ≤ 8, Task C ≤ 2.5. CPU metric time is
reported separately. Stop if any disk falls below 30 GiB free, on a correctness failure, on P2 failure, or when a stage
exceeds 1.5 × its budget (report what finished).
