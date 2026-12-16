# RIGEL-NL-01 — pre-registration (written before any Phase 1 / 2 / 3 outcome)

Registered: 2026-12-01, before running `dev.py run`, `dev.py audit`, `bench.py`. Hashes of this file and of the code
are recorded in `results/rigel_cad/nl01/LEDGER.txt` before the first gated run. Any change to this file or to the
listed code after that point invalidates the registration and must be reported as a deviation.

## 1. Baseline and environment

- Branch `dikhang_space`, HEAD `686ccd227dedfbcbbe901d9171e2c3b9de465f21` (RIGEL-CAD 1.1.1). Working tree: only the
  untracked `docs/reports/*` reports (pre-existing) and this experiment (`exps/khang/rigel_nl01/`, `results/rigel_cad/nl01/`).
- GPU: RTX 4050 Laptop, 6 GB. Python env `nested_learning` (conda).
- Encoder, tokens, per-task fits: canonical caches on K: (read-only). Per-task fits = shipped
  `RigelCAD.compute_fit` (RIGEL-ENG-01 equality), loaded by `exps/khang/rigel_cc01/run.py::fit_of`.

## 2. Pre-experiment evidence that fixed the candidate (normal-only; no anomaly label)

`results/rigel_cad/nl01/forensics/` (`exps/khang/rigel_nl01/forensics.py`):
- Task-uniform slow statistic changes W by only 1.8 / 2.0 / 3.4 % (MVTec / VisA / MPDD) → too small to move Pixel AP
  by the +0.005 promotion threshold; not selected.
- Memory-side ceiling (budget sweep, already published): fixing quantisation and eviction completely would recover at
  most +0.0044 / +0.0119 / +0.0005 Pixel AP (mean 0.0056, a|2711) → Directions C/D cannot plausibly pass +0.005.
- Residuals of each task's tokens against the memory **as stored after its write** differ from the shipped residuals
  (against the task's own fp16 coreset): Q4T@8 moment change 19 % (MPDD), 17 % (MVTec); W change 10.6 % / 10.7 %;
  only 9–32 % of the change is isotropic (not merely extra shrinkage).

## 3. Candidate: state-consistent residual geometry (SC)

Shipped (1.1.1): S_t = S_{t-1} + Σ_{x∈X_t∖C_t} r rᵀ, r = x − nn_{C_t}(x); n_t = n_{t-1} + |X_t∖C_t|.

Candidate: **S_t = S_{t-1} + Σ_{x∈X_t} r rᵀ, r = x − nn_{M̂_t}(x); n_t = n_{t-1} + |X_t|**, where M̂_t is the fast
level's key set as stored and scored immediately after task t's write (consolidated to capacity; dequantised int4
codes for `int4_triangular`). nn = Euclidean nearest key (as in the shipped `residual_moment`), fp32 chunks of 2048,
fp64 accumulation. Everything else is the shipped package: coreset (1 %, seeded greedy k-centre on the 128-d
projection), consolidation, shrinkage α = 0.5, W = shrink(S/n)^{-1/2}, energy ½ min_m ‖(q − m)W‖², read-out A1,
storage formats and byte accounting. Implementation: `exps/khang/rigel_nl01/sc.py` (`SCRigelCAD.write_task_sc`).

NL reading (project mapping): the slow level stores the outer-product memory of the fast level's gradients
(∇_m ½‖x − m‖² = −r), i.e. a full-matrix AdaGrad-type preconditioner (NL §4: AdaGrad / preconditioners as associative
memories). The candidate evaluates those gradients at the fast level's **actual** state M̂_t instead of the virtual
per-task state C_t, so the slow state at time t depends on the fast state at time t (NL Def. 2, clause 2).

Persistent bytes: identical to Q4T (same S triangle and count). Update cost: one extra nearest-key pass of the task's
tokens against ≤ 18,672 keys. Inference: unchanged.

Arms: **SC4** (candidate, int4_triangular @ 8 MiB) vs **Q4T** (RIGEL-CAD 1.1.1 int4_triangular @ 8 MiB; the isolating
ablation: identical except the residual reference). References (locked, RIGEL-CC-01 METRICS): Q4T, V1 (fp16 @ 8 MiB),
F4 (matched fast-only int4, a|2711 only), U (unbounded, descriptive). Descriptive decomposition: SC16 (fp16 with the
SC write; isolates eviction-consistency without quantisation), Phase 1 and a|2711 only.

## 4. Data and metrics

- Streams: MVTec AD (15), VisA (12), MPDD (6); task orders a/b/c and seeds 2711/2712/2713 as in RIGEL-CC-01;
  normal-only training; no task id or routing at inference; frozen DINOv2-reg ViT-B/14 @ 392.
- Primary: final macro native binned Pixel AP (`rigel_cad.metrics`, 8,192 bins). Secondary: image AUROC, forgetting
  FM (AP), acquisition AP, per-category AP, persistent bytes, update time.
- Phase 1 uses only the NL03 registered development roles (FIT for learning, EVAL held-out normals; no test images).

## 5. Gates (fixed; not to be changed after results)

### 5.1 Phase 1 — normal-only mechanism gate (`dev.py`, order a, seed 2711, memory learned from FIT images)

Mechanical (all required, else BLOCKED): SC4 fast state bitwise equal to Q4T after every task (and SC16 to V1);
equal persistent bytes; SC4 deterministic (two runs bitwise); save → load → continue bitwise (MPDD, after task 3).
Mechanism (both required, else **NL_CANDIDATE_REJECTED**, no anomaly label is read):
- H1: final-stage macro held-out normal profile NLL (Gaussian residual model with the slow level's covariance shape,
  scale profiled out; residual = whitened-nearest stored key) lower for SC4 than Q4T on ≥ 2 of 3 datasets.
- H2: final-stage macro sphericity of held-out whitened residuals higher for SC4 than Q4T on ≥ 2 of 3 datasets.

### 5.2 Phase 2 — focused downstream gate (`bench.py focused`, a|2711, 3 datasets, official test sets)

Mechanical (else BLOCKED): package Q4T per-stage metrics equal the locked RIGEL-CC-01 Q4T metrics exactly; SC4 fast
state equal to Q4T after every task; bytes ≤ 8,388,608 at every stage.
Proceed to Phase 3 only if all hold (ΔX = SC4 − locked Q4T, final stage):
(a) ΔAP > 0 on ≥ 2 of 3 datasets; (b) min ΔAP ≥ −0.005; (c) min ΔAUROC ≥ −0.005; (d) mean ΔAP over datasets ≥ +0.0025.
Otherwise: NL_CANDIDATE_REJECTED if mean ΔAP ≤ 0 or (b) or (c) fails, else NL_CANDIDATE_INCONCLUSIVE. No change of the
candidate is permitted between Phase 2 and Phase 3.

### 5.3 Phase 3 — conditional full benchmark (`bench.py full`)

Remaining 24 cells (orders a/b/c × seeds 2711/2712/2713 × 3 datasets), same code, run unattended.

### 5.4 Phase 4 — promotion gate (`bench.py final`, 27 cells; dataset mean = mean over its 9 cells)

P4.4 mean over datasets of ΔAP ≥ +0.005; P4.5 ≥ 2 datasets with positive mean ΔAP; P4.6 no dataset mean ΔAP < −0.005;
P4.7 no dataset mean ΔAUROC < −0.005; P4.8 no dataset mean ΔFM > +0.005; P4.9 mechanics (fast equality, bytes,
parity) in every cell; P4.10a ≥ 7/9 positive cells on ≥ 2 datasets; P4.10b cross-dataset mean ΔAP > 0 after dropping
each dataset's best cell.
All pass → NL_CANDIDATE_SUPPORTED → local promotion as an optional, off-by-default slow-write rule in `rigel_cad`
(fp16 and int4_triangular default behaviour bitwise unchanged; tests) → NL_CANDIDATE_PROMOTED. Mean ΔAP ≤ 0 or P4.6 /
P4.7 failing → NL_CANDIDATE_REJECTED. Otherwise NL_CANDIDATE_INCONCLUSIVE. No push.

## 6. Compute limits

Phase 1 ≈ 0.5 GPU-h; Phase 2 ≈ 0.7 GPU-h; Phase 3 ≈ 3 GPU-h (24 cells; the full-train token pass and CPU metrics
dominate). Hard stop at 6 GPU-h total → BLOCKED with partial results reported.

## 7. Known limitations stated in advance

- The official test sets were used during earlier RIGEL development; Phases 2–3 are a registered benchmark
  evaluation, not a blind confirmation.
- Phase 1 gates are necessary, not sufficient: better normal-residual fit does not imply better Pixel AP.
- Old tasks' residuals are fixed at write time; later evictions are not reflected in S (no past data is kept).
