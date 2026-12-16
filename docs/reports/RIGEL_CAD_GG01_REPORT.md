# RIGEL-CAD GG-01: geometry-guided exemplar consolidation

## Final verdict: `GG01_REJECTED_DEV`

| Question | Answer |
|---|---|
| Was H1 supported? | **No.** |
| Did slow → fast transfer improve accuracy? | **No.** Macro pixel AP fell by −0.0487, paired CI95 [−0.0608, −0.0405]. |
| Retention? | **Worse.** Forgetting AP rose from 0.0148 to 0.0687. The mean normal-token energy of the old tasks after the last task rose from 385 to 473, i.e. coverage of normal data got worse. |
| Robust? | Not applicable. The gain is negative, CI below 0. FULL was **not run**, as registered. |
| Physical memory matched? | **Yes.** Identical: 10,747,400 B of tensors, nominal 8,388,104 B. |
| Revised paper contribution? | **No.** |
| Official method | **RIGEL-CAD v1 remains official.** GG-01 is archived as a negative research result. |

---

## A. Literature and novelty audit

### A.1 Primary sources (read from `docs/papers/`)

| Source | Exact content used | Label |
|---|---|---|
| **Nested Learning** (Behrouz et al.), Def. 2 | Update frequency f_A = number of updates per unit time. A ≻ B if (1) f_A > f_B, or (2) f_A = f_B and computing B's state at time t requires A's state at time t. | PAPER_DEFINED |
| NL, Def. 3 | A nested system is K ordered levels; each level is a set of optimisation problems (L, C, Θ). A level may have a non-parametric solution. | PAPER_DEFINED |
| NL §3.3, Eq. 24–27 | Knowledge transfer between levels: direct parametric connection `M(0)(·; Θ(1))`, non-parametric `M(0)(·; C(1))`, through backpropagation, initialisation (Eq. 28) or generation. | PAPER_DEFINED |
| NL §7.1, Eq. 70–71 | CMS: a chain of MLP blocks; block ℓ is updated every C(ℓ) steps. Forgotten knowledge of one block can persist in a slower block. | PAPER_DEFINED |
| **Titans** Eq. 8 | `M_t = M_{t−1} − θ_t ∇ℓ(M_{t−1}; x_t)`. The **surprise** is the gradient of the associative loss. | PAPER_DEFINED |
| Titans Eq. 9–10, 12–14 | Momentum ("past surprise") `S_t = η_t S_{t−1} − θ_t ∇ℓ`; loss `‖M(k_t) − v_t‖²`; forgetting gate `M_t = (1 − α_t) M_{t−1} + S_t`. | PAPER_DEFINED |
| **ContCore** (arXiv 2608.15277) Eq. 2 | Greedy sampling from a base set: `z*_i = argmax_{z∈Z} d(z, Z*_{i−1} ∪ B)`, with first point `argmax d(z, B)`. | PAPER_DEFINED |
| ContCore Eq. 3 | `M_t = G_m(G_{n_t}(Z_t; M_{t−1}) ∪ M_{t−1})`, i.e. expansion then consolidation. | PAPER_DEFINED |
| ContCore Thm 4.1 | `H(O, M_T) ≤ ε_o + max_k(ε_k + Σ_{j≥k} ε̂_j)`. A Hausdorff bound, in the fixed feature metric, against the oracle coreset. | PAPER_DEFINED |
| ContCore §4.3, §5.1 | Nearest-neighbour approximation (fraction q); WRN50 layers 2+3; p = 0.01; m = 20k (MVTec) / 40k (VisA). Reports pixel **AUROC**, not AP. | PAPER_DEFINED |
| **CADIC** Eq. 1–6 | Incremental swap: add `argmax_x d(x, C)`, and delete c₁ of the closest pair while `d_max(X, C) > |C|_min`. | PAPER_DEFINED |
| CADIC Eq. 8–9 | Patch score `min_c ‖x − c‖`. Image score is the PatchCore-style re-weighted maximum. | PAPER_DEFINED |
| Mahalanobis / whitening AD (PaDiM, Gaussian AD) | Not present in `docs/papers/`. Not verified from a primary source in this audit. | UNRESOLVED |

### A.2 Project evidence about CADIC

- The author code is unavailable. The repository has `cadic_compatible_v1` (bitwise equal to the CALM-01 `A_CADIC_FP32` rule).
- **No same-hardware CADIC result exists**: `cad_research_evidence_ledger.md` A1 classifies it as IMPLEMENTATION_ONLY.
- Published CADIC numbers were therefore **not** used as a target here.

### A.3 Mapping of RIGEL-CAD and GG-01 onto NL (PROJECT_MAPPING)

**Update counts.** Fast keys K and slow statistic (S, n) are each updated **once per task boundary**. Their update counts per unit time are equal.

**Ordering in v1.**
- `S_t` needs `C_t`, the task's own fast coreset, at the same boundary.
- So fast ≻ slow follows from Def. 2 condition (2), not from a frequency difference.
- At inference, the read of the fast memory is conditioned on the slow state W (Eq. 27-type non-parametric connection).

**What GG-01 adds.**
- `K_t` depends on `W_{t−1}`, i.e. on the slow state of the previous boundary. This is a slow → fast dependency in writing.

**Dependency graph actually implemented:**

```
fast → slow    C_t ──► S_t                     (residuals against the task's own coreset)
slow → fast    W_{t−1} ──► KCenter_{W_{t−1}}(K_{t−1} ∪ C_t)      [GG-01 only]
fast + slow    (K_t, W_t) ──► e(q) = ½ min ‖qW_t − mW_t‖²         (inference)
```

**What may be claimed.** Because both states update once per task boundary, GG-01 can be described only as **NL-inspired cross-level knowledge transfer**. It is **not** a demonstrated multi-frequency CMS. The dependency is architectural. The DEV experiment shows it does **not** bring a performance benefit.

**What GG-01 does not use:**
- Titans surprise: no gradient, no momentum, no forgetting gate.
- Anomaly energy is not presented as equivalent to Titans surprise.
- The only novelty-type quantity in this study is the ContCore-style control's distance to the base set (`d(z, B)` in the projected metric). It is an explicitly defined geometric novelty proxy.

### A.4 Novelty comparison

| | What it is |
|---|---|
| RIGEL-CAD v1 already contributes | A slow level pooled across the stream (residual second moment against each task's own coreset, shrinkage whitening), under a fixed byte budget. Its byte-matched effect over the fast-only control is E − F > 0 on MVTec AD, VisA and MPDD (G3E-PAPER-01). Here V1 − F = +0.0354 [0.0275, 0.0467] on the AD 2 DEV stream as well. |
| Already established by ContCore and CADIC | Bounded-memory greedy continuation and consolidation of a patch coreset, with a Hausdorff bound (ContCore); incremental closest-pair replacement (CADIC). v1's fast level is ContCore's consolidation step without the base-set expansion. |
| What GG-01 would have introduced | Consolidation in the metric of the accumulated residual geometry (slow → fast in writing). |
| Claims that stay unsupported even if GG-01 had won | Multi-frequency CMS (equal update counts); Titans surprise; any ContCore-type guarantee (Thm 4.1 assumes one fixed metric, while `W_t` changes every task, so the bound does not transfer: UNRESOLVED); any learned NL optimisation. |

---

## B. Frozen experiment specification

The full text is `exps/khang/rigel_gg01/PREREG.md` (sha256 `12bbf2f3…302b0`). It was committed in `daef1dc` **before** the DEV stream ran. The stream stage recorded this sha256, and the metric and gate stages refuse to run if it changes.

**Candidate.** One only: `K_t = KCenter_{W_{t−1}}(K_{t−1} ∪ C_t, m)`.
- Exact 768-d whitened greedy k-centre.
- Same seeded generator draws as v1 (the projection is drawn and discarded, then the start index).
- The v1 rule at task 1.
- `C_t`, `S_t`, the shrinkage of 0.5, m = 3,925, encoder, scoring and read-out are unchanged.

**Arms:**
- V1, GG01;
- controls: F (fast-only, 5,461 keys, Euclidean), U (unbounded);
- CCW / CCE: ContCore-style expansion plus v1 consolidation, with whitened scoring at 3,925 keys / Euclidean scoring at 5,461 keys. `S_t` stays canonical, so CCW has exactly V1's W.

**DEV split: MVTec AD 2 `test_public`.**
- 8 scenarios, alphabetical stream, train on `train/` only.
- 1,084 images: 705 bad, 379 good.
- ID-list sha256 `fac5201b…ee8e`.
- **VisA-DEV was rejected** because its 240 images are a subset of the VisA official test set used by FULL.
- Exposure disclosure: v1-family AU-PRO and SegF1 on `test_public` had been reported before, with a defective mask lookup (§C.4). Pixel AP had never been computed.

**Metrics:**
- Primary: macro final-stage native binned pixel AP (`rigel_cad.metrics.evaluate_category`).
- CI: paired image bootstrap, 2,000 replicates, `boot_weights(n_s, position_s)`.
- Secondary: image AUROC, forgetting, acquisition and prequential AP, update time, latency, bytes.

**DEV gate.** All conditions are required:
- G1: Δ ≥ +0.005;
- G2: CI lower bound > 0;
- G3: no scenario loses more than 0.03;
- G4: Δ forgetting ≤ 0.005;
- G5: physical and nominal bytes ≤ V1;
- G6: correctness.

**Setting:** seed 2711, one order.

**FULL protocol:** frozen in PREREG §7, with 27 cells and gates F1–F9. It was not reached.

---

## C. Implementation audit

### C.1 Files (all new; `rigel_cad/` and every other `exps/khang/` directory untouched)

| File | Role | sha256 (prefix) |
|---|---|---|
| `exps/khang/rigel_gg01/gg.py` | method: `kcenter_w`, `cc_expand`, `fit_task`, `ArmMemory`, `Stream`, `physical_bytes` | `4d91a437` |
| `exps/khang/rigel_gg01/test_gg.py` | 7 tests (6 CPU, 1 CUDA parity) | `2514f190` |
| `exps/khang/rigel_gg01/dev.py` | DEV driver: stream / metrics / gate | `dbadee23` |
| `exps/khang/rigel_gg01/full.py` | FULL driver (written before DEV; not executed) | `26f0e2c2` |
| `exps/khang/rigel_gg01/explore.py` | owner-requested exploratory diagnostic (§D.5), not gating | `0c2295a4` |
| `exps/khang/rigel_gg01/PREREG.md` | pre-registration | `12bbf2f3` |

The v1 primitives (`ops.greedy_kcenter`, `residual_moment`, `whitener`, `energy_whitened`, `energy_euclidean`, `metrics.*`) are imported from `rigel_cad/`, not copied.

### C.2 Tests and parity

**Command:**

```
python -m pytest -q -p no:cacheprovider exps/khang/rigel_gg01/test_gg.py
```

**Results:**
- CPU: 6 passed (4.1 s).
  - `kcenter_w` is deterministic and has the same seeded start index as v1.
  - Brute-force farthest-point check in whitened space.
  - GG = v1 at task 1, differs afterwards.
  - The V1/F/U arms equal the `rigel_cad` package bitwise.
  - ContCore expansion picks its first point as the farthest from the base set.
  - Byte accounting.
- CUDA: `test_parity_with_locked_v1_mpdd` passed (75.9 s). On MPDD, order a, seed 2711, the V1, U and F arms equal the locked grids bitwise at **every stage**.

**DEV parity.** The V1 arm's `test_public` grids equal the locked AD 2 arm-E grids bitwise, at every stage, for all 8 scenarios, with identical rows (`STREAM.json → v1_parity_locked_ad2`).

**Numerics.**
- W is finite at every stage.
- The shrunk moment is positive definite, with condition numbers 15.7–22.1.

### C.3 Memory accounting (DEV, final state)

| Item | V1 | GG01 |
|---|---|---|
| Keys, fp16 | 3,925 × 1,536 = 6,028,800 B | identical |
| S, fp64 as retained | 4,718,592 B | identical |
| Count, fp64 | 8 B | identical |
| **Physical resumable tensors** | **10,747,400 B** | **10,747,400 B** |
| Registered nominal (S charged as fp32) | 8,388,104 B | 8,388,104 B |
| Serialized `torch.save` | 10,749,053 B | 10,749,133 B (see note) |
| Inference-only derived state: W fp32 / whitened keys fp32 | 2,359,296 / 12,057,600 B | identical |
| Peak extra VRAM of one consolidation | 46.8 MiB | 86.9 MiB (full 768-d z) |
| Shared frozen encoder (`rigel_cad.config.ENCODER_BYTES`) | 144,806,400 B | identical |

**Note on the serialized size.** The 80 B difference is zip metadata only. The archive's internal folder names "V1" and "GG01" differ in length and are repeated in every entry. The tensor payloads (`data/0` 6,028,800 B, `data/1` 4,718,592 B) are identical.

**Physical versus nominal budget.**
- The physical state (10.75 MB) is above 8 MiB for **both** arms, because v1 retains S in fp64 and charges it as fp32.
- This is documented, not changed.
- GG-01 is byte-matched to v1 under both definitions.

### C.4 Pre-existing defect found (not GG-01; not fixed in this task)

**The defect.**
- `rigel_cad/data.py::ad2_mask_of` and `exps/khang/nl03_multirate_01/final.py::ad2_mask_of` look up a mask by file stem only.
- In MVTec AD 2 `test_public`, **every one of the 379 good images** shares its stem with a bad image, e.g. `good/000_regular.png` and `bad/000_regular.png`.
- So every good image was given the defect mask of the same-named bad image.

**What is affected.**
- Every **local** `test_public` AU-PRO and SegF1 number: NL03-MULTIRATE-01 §10, RIGEL-CAD-01 §9, and the AD 2 table in `rigel_cad/README.md`.
- The **server** results (38.2 / 34.0) are not affected.

**What GG-01 used.** The GG-01 DEV evaluation uses the corrected assignment: a mask only for images under `test_public/bad/`, with an assertion that labels and masks agree.

**Owner request.** Fix and re-run later; recorded in memory.

---

## D. Development results (MVTec AD 2 `test_public`, seed 2711, alphabetical stream)

### D.1 Summary

| Arm | Macro pixel AP | Image AUROC | Forgetting AP | Acquisition AP | Prequential AP | Update s | Latency ms/img |
|---|---|---|---|---|---|---|---|
| **V1** | **0.2379** | 0.6913 | 0.0148 | 0.2461 | 0.1779 | 90.9 | 2.15 |
| **GG01** | **0.1893** | 0.6232 | 0.0687 | 0.2342 | 0.1644 | 100.9 | 2.08 |
| F | 0.2025 | 0.6611 | 0.0179 | 0.2124 | 0.1560 | 92.7 | 2.26 |
| U | 0.2555 | 0.7103 | 0.0013 | 0.2533 | 0.1817 | 86.8 | 6.12 |
| CCW | 0.2400 | 0.6863 | 0.0082 | 0.2426 | 0.1870 | 159.0 | 2.05 |
| CCE | 0.2098 | 0.6813 | 0.0155 | 0.2172 | 0.1566 | 180.0 | 2.26 |

Update time includes the shared per-task fit (86.8 s).

### D.2 Paired comparisons (Δ macro pixel AP, paired bootstrap CI95)

| Comparison | Δ | CI95 |
|---|---|---|
| **GG01 − V1 (gating)** | **−0.0487** | **[−0.0608, −0.0405]** |
| GG01 − CCW | −0.0507 | [−0.0630, −0.0414] |
| CCW − V1 | +0.0020 | [−0.0044, +0.0081] |
| CCE − F | +0.0073 | [+0.0020, +0.0129] |
| V1 − F | +0.0354 | [+0.0275, +0.0467] |
| U − V1 | +0.0176 | [+0.0133, +0.0238] |

### D.3 Gate

| Gate | Result |
|---|---|
| G1 Δ ≥ +0.005 | **FAIL** (−0.0487) |
| G2 CI lower bound > 0 | **FAIL** (−0.0608) |
| G3 no scenario loses more than 0.03 | **FAIL**: rice −0.210, walnuts −0.088, fruit_jelly −0.086, vial −0.053 |
| G4 Δ forgetting ≤ 0.005 | **FAIL** (+0.054) |
| G5 bytes ≤ V1 | pass (identical) |
| G6 correctness | pass (parity bitwise, finite W, positive-definite moment, tests) |

**Verdict: `GG01_REJECTED_DEV`** (`results/hope_cad/rigel_gg01/dev/DEV_VERDICT.json`). FULL was not run, as registered. No second seed, metric or heuristic was tried.

### D.4 Per scenario and retention diagnostics (why it failed)

| Scenario (position) | k_t | Keys kept, V1 | Keys kept, GG01 | Final AP, V1 | Final AP, GG01 | Δ | FM, V1 | FM, GG01 |
|---|---|---|---|---|---|---|---|---|
| can (0) | 3,231 | 723 (22 %) | 783 (24 %) | 0.0002 | 0.0001 | −0.000 | 0.000 | 0.000 |
| fabric (1) | 3,035 | 556 (18 %) | **218 (7 %)** | 0.181 | 0.227 | +0.047 | 0.010 | −0.010 |
| fruit_jelly (2) | 2,062 | 671 (33 %) | 951 (46 %) | 0.272 | 0.186 | −0.086 | 0.018 | **0.168** |
| rice (3) | 2,454 | 238 (10 %) | **54 (2 %)** | 0.450 | 0.240 | **−0.210** | 0.031 | **0.210** |
| sheet_metal (4) | 1,075 | 146 (14 %) | 66 (6 %) | 0.194 | 0.217 | +0.022 | 0.047 | 0.023 |
| vial (5) | 2,282 | 495 (22 %) | 950 (42 %) | 0.331 | 0.278 | −0.053 | 0.007 | 0.089 |
| wallplugs (6) | 2,298 | 633 (28 %) | 426 (19 %) | 0.041 | 0.020 | −0.021 | −0.010 | 0.001 |
| walnuts (7) | 3,387 | 463 (14 %) | 477 (14 %) | 0.435 | 0.347 | −0.088 | — | — |

**Coverage.** Coverage is the mean normal-token energy of a held-aside training sample per task under the stage's W; lower is better.
- After consolidation, GG01 is worse than V1 at every boundary. At the final stage the averages over the 8 tasks are 473.3 (GG01) and 385.2 (V1).
- Per boundary, the step from the pre-consolidation candidate set to the kept set costs GG01 more:
  - stage 1: 275 → 377 for GG01, 275 → 305 for V1;
  - stage 7: 440 → 473 for GG01, 362 → 385 for V1.

**Geometry drift.** `D_t` = 0.158, 0.064, 0.060, 0.025, 0.044, 0.037, 0.037. It is largest at the first boundary, which is the first GG consolidation, made with the W of a single scenario.

**Saturation.** The capacity first binds at task 1 (fabric) for V1, GG01 and CCW, and at task 2 for F and CCE (5,461 keys).

**Interpretation (diagnostic, not tuned on).**
- Greedy k-centre minimises the **maximum** distance in the chosen metric.
- `W = shrink(S/n)^(−1/2)` amplifies directions in which the pooled residuals have **small** variance.
- In the whitened metric, keys are therefore spent on tokens that are extreme along these rare directions. The k-centre allocation becomes very uneven across tasks: rice keeps 2 % of its keys, fruit_jelly 46 %.
- The **mean** normal coverage degrades for almost every task, while the scorer uses a min over keys that is dominated by typical tokens.
- In addition, `W_{t−1}` does not contain the incoming task's residual geometry. New tokens are measured in a metric that was fitted without them.
- The mismatch named in H1 (selection in P, scoring in W) is therefore not the binding problem. The selection objective (max-min coverage) in an anisotropic metric is.

**Controls.**
- ContCore-style base-set expansion does not hurt and helps a little:
  - without whitening, CCE − F = +0.0073, CI above 0;
  - with whitening, CCW − V1 = +0.0020, CI includes 0.
- Its update time is about 1.8× V1, and its peak VRAM about 3 GB.
- This is **not** a GG-01 result and was not a candidate. It is recorded as a lead only. Any use would need its own registration.

### D.5 Exploratory diagnostic on MVTec AD and VisA (owner request after the DEV run; NOT gating)

**Status.** Exploratory only, label `EXPLORATORY_NOT_GATING`.
- It ran after the DEV verdict had been written and cannot change it.
- Its cohorts are small, and VisA-DEV is part of the official VisA test set. No CI was computed and no choice is made from it.

**Setup.** Order a, seed 2711, arms V1 and GG01, final stage only. Cohorts:
- **VisA-DEV**: 240 images, 20 per class.
- **MVTec P1-dev**: 60 images, covering only bottle, carpet and hazelnut, 20 each.

**Results:**

| | MVTec P1-dev (3 classes) | VisA-DEV (12 classes) |
|---|---|---|
| Macro pixel AP, V1 / GG01 | 0.797 / 0.817 (+0.019) | 0.421 / 0.399 (−0.022) |
| Classes where GG01 is better | carpet +0.037, hazelnut +0.033 | capsules +0.017, chewinggum +0.024 |
| Classes where GG01 is worse | bottle −0.010 | **pcb4 −0.104, pcb2 −0.086, macaroni1 −0.047, pcb3 −0.034**, macaroni2 −0.012 |
| Image AUROC (macro), V1 / GG01 | — | 0.907 / 0.875; worst on macaroni1, 0.75 → 0.55 |
| Normal-token coverage after the final task (mean energy; lower is better), V1 / GG01 | 432.7 / 530.5; **worse on 15 of 15 tasks** | 506.7 / 647.0; **worse on 12 of 12 tasks** |

**Where GG-01 is weak:**
1. **Coverage of normal data** is worse on every task of all three streams (8 + 15 + 12). This is the same signature as on AD 2.
2. **Classes with fine, repetitive structure**: pcb2/3/4, macaroni1/2 on VisA; rice and walnuts on AD 2. When whitened k-centre consolidates, it spends keys on rare whitened directions and drops typical normal patches. Typical patches are what the min-distance scorer needs.
3. **Early boundaries**: drift is largest at the first GG consolidation (VisA D₁ = 0.122, AD 2 D₁ = 0.158), when `W_{t−1}` was fitted on only one or two tasks.

The small MVTec gain (+0.019, on 3 classes and 60 images) has no CI. It contradicts neither the rejection nor the coverage diagnostic, which is worse on all 15 MVTec tasks.

**Artifacts:**
- `results/hope_cad/rigel_gg01/explore/EXPLORE_mvtec.json` (sha256 prefix `98d7b216`);
- `results/hope_cad/rigel_gg01/explore/EXPLORE_visa.json` (`1b5868ad`).

---

## E. FULL benchmark results

**Not run.** The DEV gate failed (`GG01_REJECTED_DEV`), and PREREG §6–7 allow FULL only after `GG01_DEV_PASS`. `exps/khang/rigel_gg01/full.py` refuses to start without that verdict.

The optional 27-task long-stream test was also not run, since it requires a sealed FULL verdict.

---

## F. Final scientific verdict

**`GG01_REJECTED_DEV`**

- **Hypothesis H1:** not supported. Geometry-guided consolidation lowered macro pixel AP by 0.049 (CI95 [−0.061, −0.041]).
- **Slow → fast transfer:** the dependency was implemented and verified, but it **hurt** accuracy.
- **Retention:** deteriorated.
  - Forgetting rose from 0.015 to 0.069.
  - Normal-token coverage of the old tasks got worse at every boundary.
  - Key allocation across tasks became very uneven, from 2 % to 46 %.
- **Robustness:** not applicable (negative effect).
- **Physical memory:** matched exactly, at 10,747,400 B for both arms. This is above 8 MiB for v1 too, as documented.
- **Paper contribution:** no revision. The v1 claim (slow level, E − F) is independently re-confirmed on this DEV stream: V1 − F = +0.035 [0.028, 0.047].
- **Official method:** **RIGEL-CAD v1 remains official.** GG-01 stays an archived negative experiment under `exps/khang/rigel_gg01/`.

---
