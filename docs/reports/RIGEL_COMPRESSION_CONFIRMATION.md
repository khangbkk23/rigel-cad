# RIGEL-CC-01: Compression Confirmation & Final Promotion Gate

- **Task:** owner task "RIGEL-CAD — Compression Confirmation & Final Promotion Gate" (2026-11-26).
- **Status:** DONE.

**Outcome:** **`COMPRESSION_BENCHMARK_SUPPORTED`** for candidate **Q4T** (int4 keys + triangular residual statistic, 18,672 keys in 8 MiB).

RIGEL-CAD v1 was **not** overwritten. Promotion needs the owner's review.

---

## 0. Executive summary

1. **Correctness audit: PASS.** It covered:
   - the AD 2 mask lookup (0 errors over 1,084 images);
   - the fp16, int8 and int4 representations;
   - the triangular-S round trip, with W bitwise equal to the full-fp32 W;
   - save → load → continue for all 7 arms: 6 are bitwise; Q8 differs by 6·10⁻⁶ relative energy (numerical class).
   V1 reproduces the locked benchmark **bitwise**: grids at every stage on MVTec, VisA and MPDD, and metrics at every stage. In every robustness cell, V1's final pixel AP equals the locked value exactly.
2. **Provisional gate** (order a, seed 2711; candidate vs V1). Only **Q4T** passes all 7 gates:
   - mean Δ pixel AP **+0.0204**;
   - MVTec +0.0377, VisA +0.0146, MPDD +0.0088;
   - image AUROC +0.010 / +0.036 / +0.020;
   - forgetting −0.026 / −0.007 / −0.012;
   - worst category −0.019.

   The other candidates fail:
   - **Q8T** fails G6 only: VisA pcb4 −0.0356, beyond the −0.03 limit, with a mean of +0.0162;
   - **Q8** fails G6: VisA pcb4 −0.0382;
   - **T16** fails G1, G2, G5 and G6.
3. **Robustness** for Q4T (3 orders × 3 seeds × 3 datasets): **`COMPRESSION_BENCHMARK_SUPPORTED`.**
   - Mean Δ pixel AP over 9 cells: MVTec **+0.0366 ± 0.0066** (9/9 cells > 0), VisA **+0.0233 ± 0.0052** (9/9), MPDD **+0.0069 ± 0.0058** (7/9).
   - Image AUROC +0.010 / +0.022 / +0.013.
   - Forgetting −0.024 / −0.011 / −0.009.
   - Negative classes exist. The worst are MVTec zipper −0.073 (2 cells) and VisA macaroni1 −0.031; MPDD connector and metal_plate are slightly negative in most cells.
4. **Costs and caveats:**
   - The head latency rises from 2.2 to 8.0 ms per image, and the runtime GPU working set from 26 to 117 MB, because the keys are dequantised to fp32. Both are still small next to the backbone (about 33 ms and 0.35 GB).
   - The int4 representation is lossy: a median 15–25 % change in single-token energy, and 19–25 % of nearest-key assignments change. Its benefit comes from 4.8× more keys, not from fidelity.
   - Q4T was found **after** the D1 DEV results were seen, and every test set here was exposed before. The result is **benchmark-supported**, not an unbiased held-out validation.

---

## 1. Provenance and integrity

| Item | Value |
|---|---|
| Evaluation spec | `exps/khang/rigel_cc01/SPEC.md`, sha256 `f1a26f661e4020e8acf76abe9010442f24b8f15925247734624eabd93245698c`. Registered 2026-11-26T17:53:28+07:00, before any MVTec / VisA / MPDD result of T16 / Q8 / Q8T / Q4T / F8 / F4 |
| Ledger | `results/hope_cad/rigel_cc01/SPEC_LEDGER.txt`. All stages assert the spec hash |
| Candidate code (frozen, unchanged) | `exps/khang/rigel_q8/q8.py` `3d862fa2…`, `exps/khang/rigel_q8/d1.py`, `exps/khang/rigel_gg01/gg.py`. Full hashes are in the ledger* |
| CC-01 code | `exps/khang/rigel_cc01/cc.py` (F4 control, persistence and restore), `run.py` (audit / stream / metrics / gate), `robust.py`. Hashes are in the ledger |
| v1 package | `rigel_cad/` at HEAD bc34f76, unmodified (`git status` clean for `rigel_cad/`) |
| Tokens | Canonical cache DINOv2 caches through `exps.khang.nl03_pressure_00.core.bind()`, read-only. **No feature regenerated** |
| Per-task fits | MVTec / VisA s2711: the GG-01 cache. MPDD s2711 and all s2712 / s2713 fits: computed by `gg.fit_task` (the v1 computation) into `$RIGEL_CACHE/rigel_cc01/fit/` |
| Locked references | `$RIGEL_CACHE/nl03_multirate_01/bench/*_a2711/E` grids; `results/hope_cad/nl03_multirate_01/bench/METRICS_*`; `results/hope_cad/g3e_paper_01/cells/METRICS_{A1,A2,A3}_*` |

\* **Disclosure.** At registration the source-hash listing was cut short after the first line, because `head` closed the pipe. The remaining hashes were appended at 19:5x the same day, with a note. None of those files was edited after registration: `rigel_cad/` is clean against HEAD, and the mtimes are `q8.py` 16:29, `d1.py` 16:55 and `gg.py` 10:58, all before the 17:53 registration. `exps/khang/rigel_cc01/run.py` was edited once after the primary cell, at 18:54. That edit only added an optional arm subset to the `stream` CLI for the robustness cells, which use V1 and Q4T only. The primary-cell computation is unchanged. The ledger holds the final code hashes.

**Exposure and selection disclosure:**
- **Q8T** passed its registered DEV gate (`exps/khang/rigel_q8/PREREG.md`, `Q8T_DEV_PASS`).
- **T16, Q8 and Q4T** are exploratory. They were chosen after earlier DEV results had been seen (S3 / D1 on MVTec AD 2 test_public).
- **F4** is a control introduced here (int4 fast-only, cap ⌊8 MiB / 386⌋ = 21,732), the int4 counterpart of F8. It is not eligible.
- **The test sets were exposed before.** The official MVTec AD, VisA and MPDD test sets were evaluated in earlier work (G3E-PAPER-01 and before). No candidate hyperparameter was tuned on them in this task; caps and quantisers are fixed by byte arithmetic. They are still not fresh.

---

## 2. Correctness audit (`results/hope_cad/rigel_cc01/AUDIT.json`: PASS)

| # | Check | Result |
|---|---|---|
| 1 | AD 2 mask lookup (`rigel_cad.data.ad2_mask_of`, fixed in bc34f76) | 379 good → None; 705 bad → `ground_truth/bad/<stem>_mask.png`; **0 wrong**. The unit test with identical stems passes. No patch needed |
| 2 | fp16 keys | Lossless storage of the given fp16 unit tokens |
| 2 | int8 (per-key absmax / 127, fp16 scale; 770 B) | Range ≤ 127, idempotent; the dequantised values are exactly what is scored |
| 2 | int4 (per-key absmax / 7, fp16 scale; 2 per byte; 386 B) | Range ≤ 7, idempotent, pack / unpack bitwise round trip |
| 3 | Triangular S (295,296 fp32 values) | unpack(pack(S)) = fp32(S) exactly; W from the triangle is **bitwise** equal to W from the full fp32 matrix; fp32 vs fp64 W relative difference 6.3·10⁻⁹ |
| 4 | Save / load / continue (MPDD a2711; tasks 0–2 → persist → reload → tasks 3–5) | V1, T16, Q8T, Q4T, F8, F4: keys, W and energies **bitwise** (mathematical equivalence). Q8: keys bitwise; W relative difference 2.1·10⁻⁸; max relative energy difference **6.3·10⁻⁶** ≤ 1e-4 (numerical approximation, because S is persisted as fp32) |
| 5 | Equivalence classes | See below |
| 6 | Accounting | §4 |
| — | Unit tests | `pytest rigel_cad/tests/test_unit.py exps/khang/rigel_q8/test_q8.py`: **18 passed** |
| — | V1 parity | Grids bitwise equal to the locked E grids at every stage on all 33 categories (a2711) and on the b2711 / c2711 cells with locked grids. Metrics equal to the locked METRICS at every stage (a2711, 3 datasets). Final pixel AP equal to the locked value in all 27 robustness cells |

**The three kinds of "equivalence":**
- **Mathematical equivalence.** The triangular S is the same symmetric matrix as the full fp32 S. W is bitwise identical, so T16, Q8T and Q4T restore bitwise.
- **Numerical approximation.** Persisting S in fp32 instead of the fp64 accumulator (Q8, and V1 if it were saved at fp32) changes W at about 1e-8 relative and the energy at ≤ 6.3e-6 relative. This is within the stated scoring tolerance (1e-4), and no metric depends on it at reported precision.
- **Representational approximation** (part of the method, not a tolerance). int8 and int4 change the stored keys:
  - int8: median single-token relative energy change 0.10–0.14 %, nearest key changed for 0.5–0.6 % of tokens;
  - int4: median 15–25 %, p99 66–133 %, nearest key changed for 19–25 % of tokens, key cosine ≥ 0.856.
  The benchmark measures the net effect.

---

## 3. Registered benchmark (primary cell: order a, seed 2711)

#### Main table (order a, seed 2711, final model)

| Dataset | Arm | Keys | Pixel AP | Image AUROC | Acq AP | FM | Preq AP | Update s | Head ms/img |
|---|---|---|---|---|---|---|---|---|---|
| MVTec AD | V1 | 3,925 | 0.5927 | 0.9826 | 0.6129 | 0.0333 | 0.6395 | 137.3 | 2.18 |
| MVTec AD | T16 | 4,692 | 0.6035 | 0.9859 | 0.6127 | 0.0233 | 0.6420 | 163.0 | 2.12 |
| MVTec AD | Q8 | 7,830 | 0.6167 | 0.9863 | 0.6232 | 0.0207 | 0.6507 | 142.5 | 3.47 |
| MVTec AD | Q8T | 9,360 | 0.6252 | 0.9901 | 0.6258 | 0.0168 | 0.6531 | 149.6 | 4.13 |
| MVTec AD | Q4T | 18,672 | 0.6304 | 0.9926 | 0.6269 | 0.0074 | 0.6559 | 130.2 | 8.02 |
| MVTec AD | F8 | 10,894 | 0.5889 | 0.9829 | 0.6027 | 0.0275 | 0.6362 | 121.1 | 4.61 |
| MVTec AD | F4 | 21,732 | 0.6145 | 0.9923 | 0.6137 | 0.0069 | 0.6473 | 132.7 | 8.91 |
| VisA | V1 | 3,925 | 0.4603 | 0.9349 | 0.4638 | 0.0119 | 0.4934 | 683.7 | 2.16 |
| VisA | T16 | 4,692 | 0.4567 | 0.9521 | 0.4664 | 0.0163 | 0.4930 | 708.3 | 2.15 |
| VisA | Q8 | 7,830 | 0.4601 | 0.9603 | 0.4680 | 0.0148 | 0.4991 | 751.9 | 3.47 |
| VisA | Q8T | 9,360 | 0.4671 | 0.9597 | 0.4699 | 0.0116 | 0.5019 | 766.2 | 4.15 |
| VisA | Q4T | 18,672 | 0.4749 | 0.9707 | 0.4680 | 0.0053 | 0.4974 | 722.3 | 8.02 |
| VisA | F8 | 10,894 | 0.4124 | 0.9313 | 0.4329 | 0.0243 | 0.4600 | 747.4 | 4.60 |
| VisA | F4 | 21,732 | 0.4277 | 0.9386 | 0.4384 | 0.0145 | 0.4650 | 738.4 | 8.92 |
| MPDD | V1 | 3,925 | 0.5082 | 0.9399 | 0.5163 | 0.0128 | 0.3433 | 28.8 | 2.10 |
| MPDD | T16 | 4,692 | 0.5017 | 0.9484 | 0.5172 | 0.0206 | 0.3428 | 25.9 | 2.17 |
| MPDD | Q8 | 6,965 | 0.5174 | 0.9628 | 0.5177 | 0.0012 | 0.3453 | 17.7 | 2.60 |
| MPDD | Q8T | 6,965 | 0.5174 | 0.9628 | 0.5177 | 0.0012 | 0.3453 | 17.7 | 2.59 |
| MPDD | Q4T | 6,965 | 0.5170 | 0.9598 | 0.5175 | 0.0012 | 0.3475 | 17.7 | 2.56 |
| MPDD | F8 | 6,965 | 0.4920 | 0.9631 | 0.4881 | -0.0001 | 0.3252 | 17.7 | 2.37 |
| MPDD | F4 | 6,965 | 0.4850 | 0.9605 | 0.4799 | -0.0004 | 0.3188 | 17.7 | 2.38 |

#### Paired deltas vs V1 (CI95, registered bootstrap)

| Dataset | Comparison | Δ Pixel AP [CI95] | Δ Image AUROC [CI95] | Δ FM | Δ Acq | Δ Preq |
|---|---|---|---|---|---|---|
| MVTec AD | T16-V1 | +0.0109 [+0.0066, +0.0152] | +0.0033 [-0.0021, +0.0092] | -0.0100 | -0.0002 | +0.0025 |
| MVTec AD | Q8-V1 | +0.0240 [+0.0197, +0.0284] | +0.0037 [-0.0014, +0.0094] | -0.0126 | +0.0103 | +0.0111 |
| MVTec AD | Q8T-V1 | +0.0326 [+0.0277, +0.0367] | +0.0075 [+0.0023, +0.0133] | -0.0164 | +0.0129 | +0.0135 |
| MVTec AD | Q4T-V1 | +0.0377 [+0.0326, +0.0421] | +0.0100 [+0.0055, +0.0153] | -0.0258 | +0.0139 | +0.0163 |
| MVTec AD | Q8T-F8 | +0.0363 [+0.0300, +0.0444] | +0.0072 [+0.0015, +0.0131] | -0.0106 | +0.0231 | +0.0168 |
| MVTec AD | Q8-F8 | +0.0278 [+0.0211, +0.0361] | +0.0034 [-0.0024, +0.0091] | -0.0068 | +0.0205 | +0.0145 |
| MVTec AD | Q4T-F4 | +0.0159 [+0.0111, +0.0223] | +0.0003 [-0.0022, +0.0029] | +0.0005 | +0.0132 | +0.0085 |
| MVTec AD | F8-V1 | -0.0038 [-0.0122, +0.0027] | +0.0003 [-0.0052, +0.0063] | -0.0058 | -0.0102 | -0.0033 |
| MVTec AD | F4-V1 | +0.0218 [+0.0138, +0.0284] | +0.0097 [+0.0048, +0.0153] | -0.0264 | +0.0007 | +0.0078 |
| VisA | T16-V1 | -0.0036 [-0.0100, +0.0038] | +0.0172 [+0.0082, +0.0263] | +0.0044 | +0.0026 | -0.0004 |
| VisA | Q8-V1 | -0.0001 [-0.0063, +0.0069] | +0.0254 [+0.0168, +0.0345] | +0.0029 | +0.0042 | +0.0057 |
| VisA | Q8T-V1 | +0.0069 [+0.0012, +0.0135] | +0.0248 [+0.0162, +0.0336] | -0.0003 | +0.0061 | +0.0085 |
| VisA | Q4T-V1 | +0.0146 [+0.0085, +0.0215] | +0.0357 [+0.0272, +0.0443] | -0.0066 | +0.0042 | +0.0040 |
| VisA | Q8T-F8 | +0.0547 [+0.0473, +0.0622] | +0.0284 [+0.0195, +0.0380] | -0.0127 | +0.0370 | +0.0419 |
| VisA | Q8-F8 | +0.0477 [+0.0405, +0.0554] | +0.0290 [+0.0195, +0.0386] | -0.0095 | +0.0351 | +0.0392 |
| VisA | Q4T-F4 | +0.0471 [+0.0399, +0.0539] | +0.0320 [+0.0245, +0.0399] | -0.0093 | +0.0296 | +0.0324 |
| VisA | F8-V1 | -0.0478 [-0.0557, -0.0398] | -0.0036 [-0.0146, +0.0072] | +0.0124 | -0.0309 | -0.0334 |
| VisA | F4-V1 | -0.0325 [-0.0400, -0.0242] | +0.0037 [-0.0059, +0.0138] | +0.0026 | -0.0254 | -0.0284 |
| MPDD | T16-V1 | -0.0066 [-0.0130, +0.0009] | +0.0084 [-0.0025, +0.0201] | +0.0078 | +0.0010 | -0.0005 |
| MPDD | Q8-V1 | +0.0091 [+0.0014, +0.0184] | +0.0229 [+0.0107, +0.0372] | -0.0116 | +0.0014 | +0.0020 |
| MPDD | Q8T-V1 | +0.0091 [+0.0014, +0.0184] | +0.0229 [+0.0107, +0.0372] | -0.0116 | +0.0014 | +0.0020 |
| MPDD | Q4T-V1 | +0.0088 [+0.0002, +0.0190] | +0.0199 [+0.0081, +0.0339] | -0.0116 | +0.0012 | +0.0042 |
| MPDD | Q8T-F8 | +0.0254 [+0.0184, +0.0339] | -0.0003 [-0.0079, +0.0087] | +0.0013 | +0.0295 | +0.0201 |
| MPDD | Q8-F8 | +0.0254 [+0.0184, +0.0339] | -0.0003 [-0.0079, +0.0087] | +0.0013 | +0.0295 | +0.0201 |
| MPDD | Q4T-F4 | +0.0321 [+0.0239, +0.0420] | -0.0007 [-0.0088, +0.0081] | +0.0016 | +0.0376 | +0.0287 |
| MPDD | F8-V1 | -0.0162 [-0.0264, -0.0058] | +0.0232 [+0.0080, +0.0396] | -0.0129 | -0.0281 | -0.0181 |
| MPDD | F4-V1 | -0.0232 [-0.0346, -0.0117] | +0.0206 [+0.0058, +0.0375] | -0.0132 | -0.0364 | -0.0245 |

#### Gate

| Candidate | G1 mean ΔAP ≥ .005 | G2 ≥2 improve | G3 no ds < −.01 | G4 ΔAUROC ≥ −.005 | G5 ΔFM ≤ .005 | G6 no cat < −.03 | G7 acct+correct | Mean ΔAP | Worst ds ΔAP | Worst cat ΔAP | Mean head ms | PASS |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| T16 | ✗ | ✗ | ✓ | ✓ | ✗ | ✗ | ✓ | +0.0002 | -0.0066 | -0.0629 | 2.15 | fail |
| Q8 | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | +0.0110 | -0.0001 | -0.0382 | 3.18 | fail |
| Q8T | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | +0.0162 | +0.0069 | -0.0356 | 3.62 | fail |
| Q4T | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | +0.0204 | +0.0088 | -0.0194 | 6.20 | **PASS** |

#### Accounting (bytes)

| Dataset | Arm | L logical (max) | P persisted | F file | R scoring peak (GPU) | R resident fp32 keys+W+mW |
|---|---|---|---|---|---|---|
| MVTec AD | V1 | 8,388,104 | 10,747,400 | 10,749,300 | 53,037,056 | 26,474,496 |
| MVTec AD | T16 | 8,388,104 | 8,388,104 | 8,390,077 | 62,635,520 | 31,186,944 |
| MVTec AD | Q8 | 8,388,404 | 8,388,404 | 8,390,507 | 102,216,192 | 50,466,816 |
| MVTec AD | Q8T | 8,388,392 | 8,388,392 | 8,390,581 | 119,494,144 | 59,867,136 |
| MVTec AD | Q4T | 8,388,584 | 8,388,584 | 8,390,773 | 233,920,000 | 117,080,064 |
| MVTec AD | F8 | 8,388,380 | 8,388,380 | 8,390,077 | 102,360,576 | 33,466,368 |
| MVTec AD | F4 | 8,388,552 | 8,388,552 | 8,390,269 | 202,243,584 | 66,760,704 |
| VisA | V1 | 8,388,104 | 10,747,400 | 10,749,300 | 54,506,496 | 26,474,496 |
| VisA | T16 | 8,388,104 | 8,388,104 | 8,390,077 | 63,255,552 | 31,186,944 |
| VisA | Q8 | 8,388,404 | 8,388,404 | 8,390,507 | 102,272,000 | 50,466,816 |
| VisA | Q8T | 8,388,392 | 8,388,392 | 8,390,581 | 120,418,304 | 59,867,136 |
| VisA | Q4T | 8,388,584 | 8,388,584 | 8,390,773 | 234,844,160 | 117,080,064 |
| VisA | F8 | 8,388,380 | 8,388,380 | 8,390,077 | 101,971,968 | 33,466,368 |
| VisA | F4 | 8,388,552 | 8,388,552 | 8,390,269 | 201,854,976 | 66,760,704 |
| MPDD | V1 | 8,388,104 | 10,747,400 | 10,749,300 | 52,261,888 | 26,474,496 |
| MPDD | T16 | 8,388,104 | 8,388,104 | 8,390,077 | 62,267,392 | 31,186,944 |
| MPDD | Q8 | 7,722,354 | 7,722,354 | 7,724,459 | 90,033,152 | 45,152,256 |
| MPDD | Q8T | 6,544,242 | 6,544,242 | 6,546,421 | 90,033,152 | 45,152,256 |
| MPDD | Q4T | 3,869,682 | 3,869,682 | 3,871,861 | 90,033,152 | 45,152,256 |
| MPDD | F8 | 5,363,050 | 5,363,050 | 5,364,733 | 66,277,376 | 21,396,480 |
| MPDD | F4 | 2,688,490 | 2,688,490 | 2,690,173 | 66,277,376 | 21,396,480 |

#### Quantisation distortion on V1 final keys (label-free; 4,096 train tokens per task)

| Dataset | Format | median rel ΔE | p99 rel ΔE | nearest-key changed | cos min | rel L2 median |
|---|---|---|---|---|---|---|
| MVTec AD | int8 | 0.0010 | 0.0048 | 0.0053 | 0.9996 | 0.0118 |
| MVTec AD | int4 | 0.1506 | 0.6608 | 0.1938 | 0.8913 | 0.2143 |
| VisA | int8 | 0.0011 | 0.0056 | 0.0057 | 0.9996 | 0.0118 |
| VisA | int4 | 0.1792 | 0.6631 | 0.2318 | 0.8787 | 0.2142 |
| MPDD | int8 | 0.0014 | 0.0084 | 0.0064 | 0.9995 | 0.0121 |
| MPDD | int4 | 0.2501 | 1.3320 | 0.2451 | 0.8563 | 0.2194 |

#### Per-class final pixel AP (V1 → candidates), categories with any candidate Δ < −0.01 marked

**MVTec AD**

| Class | V1 | T16 | Q8 | Q8T | Q4T | F8 | F4 |
|---|---|---|---|---|---|---|---|
| bottle | 0.833 | 0.844 | 0.837 | 0.834 | 0.845 | 0.852 | 0.851 |
| cable | 0.485 | 0.510 | 0.534 | 0.536 | 0.524 | 0.534 | 0.544 |
| capsule | 0.472 | 0.489 | 0.543 | 0.531 | 0.575 | 0.475 | 0.547 |
| carpet | 0.703 | 0.717 | 0.771 | 0.755 | 0.728 | 0.767 | 0.736 |
| grid | 0.485 | 0.493 | 0.491 | 0.499 | 0.502 | 0.465 | 0.477 |
| hazelnut | 0.756 | 0.785 | 0.786 | 0.792 | 0.804 | 0.788 | 0.805 |
| leather | 0.427 | 0.471 | 0.452 | 0.509 | 0.483 | 0.401 | 0.408 |
| metal_nut | 0.637 | 0.653 | 0.701 | 0.709 | 0.730 | 0.688 | 0.719 |
| pill | 0.510 | 0.531 | 0.538 | 0.525 | 0.544 | 0.486 | 0.542 |
| screw | 0.491 | 0.488 | 0.469 (**-0.022**) | 0.534 | 0.570 | 0.418 | 0.556 |
| tile | 0.725 | 0.726 | 0.732 | 0.732 | 0.719 | 0.658 | 0.651 |
| toothbrush | 0.661 | 0.652 | 0.655 | 0.657 | 0.660 | 0.652 | 0.659 |
| transistor | 0.449 | 0.434 (**-0.015**) | 0.454 | 0.477 | 0.502 | 0.472 | 0.521 |
| wood | 0.669 | 0.668 | 0.670 | 0.667 | 0.676 | 0.650 | 0.656 |
| zipper | 0.586 | 0.594 | 0.616 | 0.621 | 0.591 | 0.527 | 0.545 |

**VisA**

| Class | V1 | T16 | Q8 | Q8T | Q4T | F8 | F4 |
|---|---|---|---|---|---|---|---|
| candle | 0.422 | 0.434 | 0.443 | 0.440 | 0.420 | 0.393 | 0.401 |
| capsules | 0.606 | 0.603 | 0.611 | 0.613 | 0.611 | 0.577 | 0.589 |
| cashew | 0.652 | 0.648 | 0.667 | 0.671 | 0.703 | 0.612 | 0.626 |
| chewinggum | 0.671 | 0.683 | 0.674 | 0.683 | 0.700 | 0.583 | 0.609 |
| fryum | 0.411 | 0.424 | 0.438 | 0.442 | 0.452 | 0.288 | 0.324 |
| macaroni1 | 0.182 | 0.156 (**-0.026**) | 0.148 (**-0.034**) | 0.160 (**-0.022**) | 0.179 | 0.131 | 0.111 |
| macaroni2 | 0.094 | 0.128 | 0.108 | 0.127 | 0.126 | 0.079 | 0.091 |
| pcb1 | 0.784 | 0.721 (**-0.063**) | 0.776 | 0.793 | 0.806 | 0.771 | 0.798 |
| pcb2 | 0.417 | 0.396 (**-0.020**) | 0.393 (**-0.023**) | 0.398 (**-0.019**) | 0.403 (**-0.014**) | 0.378 | 0.406 |
| pcb3 | 0.391 | 0.418 | 0.411 | 0.424 | 0.395 | 0.352 | 0.348 |
| pcb4 | 0.375 | 0.352 (**-0.023**) | 0.337 (**-0.038**) | 0.340 (**-0.036**) | 0.373 | 0.311 | 0.342 |
| pipe_fryum | 0.520 | 0.517 | 0.516 | 0.516 | 0.529 | 0.476 | 0.488 |

**MPDD**

| Class | V1 | T16 | Q8 | Q8T | Q4T | F8 | F4 |
|---|---|---|---|---|---|---|---|
| bracket_black | 0.182 | 0.184 | 0.197 | 0.197 | 0.191 | 0.219 | 0.214 |
| bracket_brown | 0.383 | 0.343 (**-0.040**) | 0.407 | 0.407 | 0.436 | 0.354 | 0.351 |
| bracket_white | 0.061 | 0.076 | 0.080 | 0.080 | 0.078 | 0.038 | 0.036 |
| connector | 0.767 | 0.746 (**-0.021**) | 0.758 | 0.758 | 0.747 (**-0.019**) | 0.736 | 0.725 |
| metal_plate | 0.884 | 0.885 | 0.885 | 0.885 | 0.877 | 0.846 | 0.833 |
| tubes | 0.772 | 0.776 | 0.777 | 0.777 | 0.773 | 0.760 | 0.751 |

---

## 4. Memory accounting: reading

**Under convention L (registered), every arm is at or below 8,388,608 B at every task boundary**, asserted in the stream.

**Under convention P (persisted payload):**
- every candidate is ≤ 8,388,608 B (Q4T: 8,388,584 B);
- V1 persists 10,747,400 B, because it stores S in fp64. This is the known v1 limitation L1, and V1 is exempt as the reference.

**Serialized file (F).** The `torch.save` container adds about 2.1–2.2 kB. So every compressed arm's file is slightly **above** 8 MiB (Q4T: 8,390,773 B), even though its tensor payload fits. A raw binary layout without container metadata would fit. That is a packaging detail and was not changed here.

**Runtime (R).** Scoring dequantises the keys to fp32 and pre-whitens them (K·W), so the GPU working set grows with the number of keys:
- V1: 26.5 MB resident;
- Q4T: 117 MB resident, with a scoring peak of about 235 MB.

Keeping the dequantised keys in fp16 would halve this. That was not tested and is not part of the candidate.

**Latency.** Head energy p50: V1 2.1–2.2 ms per image; Q4T 8.0 ms per image on MVTec and VisA, 2.6 ms on MPDD (fewer keys there). The frozen backbone costs about 33 ms per image on this GPU (RTX 4050 Laptop).

**Update time.** The total stream update time is dominated by the shared v1 fit, for example VisA 665 s of 722 s. Q4T's consolidation adds 57 s on VisA, versus 18 s for V1.

## 5. Nested-Learning sanity check (slow level at matched storage)

The slow level was compared with its fast-only control at the same key format and the same 8 MiB:
- Q8T − F8: +0.036 / +0.055 / +0.025 pixel AP;
- Q4T − F4: **+0.016 / +0.047 / +0.032**.

All six have a paired CI95 lower bound > 0, so the slow level's contribution survives compression.

**New fact, reported for the paper.** With int4 storage, the fast-only F4 (21,732 keys) **beats V1 on MVTec** (+0.022, CI [0.014, 0.028]). It loses on VisA (−0.033) and MPDD (−0.023). The v1 claim "slow level > spending its bytes on fp16 keys" still holds. A byte-matched comparison must state the key format.

## 6. Conditional robustness: Q4T vs V1 (`ROBUST.json`)

The 27 cells are orders {a, b, c} × seeds {2711, 2712, 2713} × 3 datasets.
- V1 was recomputed in every cell; its final pixel AP equals the locked METRICS value exactly in **27/27** cells.
- V1 grids are also bitwise equal to the locked grids where those grids exist (a2711, b2711, c2711).

| Dataset | Cell | V1 AP | Q4T AP | Δ AP | Δ AUROC | Δ FM | Δ Acq | V1 = locked |
|---|---|---|---|---|---|---|---|---|
| MVTec AD | a\|2711 | 0.5927 | 0.6304 | +0.0377 | +0.0100 | -0.0258 | +0.0139 | ✓ |
| MVTec AD | a\|2712 | 0.6016 | 0.6284 | +0.0267 | +0.0076 | -0.0156 | +0.0153 | ✓ |
| MVTec AD | a\|2713 | 0.5895 | 0.6296 | +0.0401 | +0.0053 | -0.0215 | +0.0193 | ✓ |
| MVTec AD | b\|2711 | 0.5930 | 0.6345 | +0.0416 | +0.0111 | -0.0293 | +0.0113 | ✓ |
| MVTec AD | b\|2712 | 0.5925 | 0.6309 | +0.0385 | +0.0094 | -0.0255 | +0.0120 | ✓ |
| MVTec AD | b\|2713 | 0.5879 | 0.6299 | +0.0420 | +0.0113 | -0.0296 | +0.0103 | ✓ |
| MVTec AD | c\|2711 | 0.5974 | 0.6319 | +0.0345 | +0.0087 | -0.0223 | +0.0121 | ✓ |
| MVTec AD | c\|2712 | 0.6065 | 0.6315 | +0.0250 | +0.0085 | -0.0162 | +0.0074 | ✓ |
| MVTec AD | c\|2713 | 0.5889 | 0.6321 | +0.0432 | +0.0156 | -0.0286 | +0.0090 | ✓ |
| VisA | a\|2711 | 0.4603 | 0.4749 | +0.0146 | +0.0357 | -0.0066 | +0.0042 | ✓ |
| VisA | a\|2712 | 0.4522 | 0.4760 | +0.0238 | +0.0250 | -0.0082 | +0.0128 | ✓ |
| VisA | a\|2713 | 0.4494 | 0.4776 | +0.0282 | +0.0186 | -0.0161 | +0.0075 | ✓ |
| VisA | b\|2711 | 0.4489 | 0.4737 | +0.0248 | +0.0195 | -0.0082 | +0.0143 | ✓ |
| VisA | b\|2712 | 0.4497 | 0.4677 | +0.0180 | +0.0203 | -0.0078 | +0.0099 | ✓ |
| VisA | b\|2713 | 0.4409 | 0.4727 | +0.0318 | +0.0231 | -0.0199 | +0.0094 | ✓ |
| VisA | c\|2711 | 0.4475 | 0.4714 | +0.0239 | +0.0158 | -0.0101 | +0.0081 | ✓ |
| VisA | c\|2712 | 0.4520 | 0.4722 | +0.0202 | +0.0182 | -0.0127 | +0.0068 | ✓ |
| VisA | c\|2713 | 0.4535 | 0.4781 | +0.0246 | +0.0234 | -0.0102 | +0.0060 | ✓ |
| MPDD | a\|2711 | 0.5082 | 0.5170 | +0.0088 | +0.0199 | -0.0116 | +0.0012 | ✓ |
| MPDD | a\|2712 | 0.5160 | 0.5227 | +0.0068 | +0.0043 | -0.0107 | -0.0038 | ✓ |
| MPDD | a\|2713 | 0.5056 | 0.5114 | +0.0058 | +0.0206 | -0.0108 | +0.0003 | ✓ |
| MPDD | b\|2711 | 0.5030 | 0.5171 | +0.0141 | +0.0132 | -0.0140 | +0.0023 | ✓ |
| MPDD | b\|2712 | 0.5164 | 0.5228 | +0.0063 | +0.0031 | -0.0059 | +0.0009 | ✓ |
| MPDD | b\|2713 | 0.5028 | 0.5114 | +0.0086 | +0.0102 | -0.0132 | -0.0025 | ✓ |
| MPDD | c\|2711 | 0.5020 | 0.5171 | +0.0151 | +0.0217 | -0.0079 | +0.0072 | ✓ |
| MPDD | c\|2712 | 0.5244 | 0.5228 | -0.0016 | +0.0151 | -0.0039 | -0.0052 | ✓ |
| MPDD | c\|2713 | 0.5131 | 0.5114 | -0.0017 | +0.0102 | -0.0037 | -0.0053 | ✓ |

| Dataset | Δ AP mean ± std [min, max] | cells Δ AP > 0 | Δ AUROC mean ± std | Δ FM mean ± std | Δ Acq mean ± std | V1 → Q4T AP (9-cell mean) |
|---|---|---|---|---|---|---|
| MVTec AD | +0.0366 ± 0.0066 [+0.0250, +0.0432] | 9/9 | +0.0097 ± 0.0029 | -0.0238 ± 0.0053 | +0.0123 ± 0.0035 | 0.5944 → 0.6310 |
| VisA | +0.0233 ± 0.0052 [+0.0146, +0.0318] | 9/9 | +0.0222 ± 0.0059 | -0.0111 ± 0.0044 | +0.0088 ± 0.0032 | 0.4505 → 0.4738 |
| MPDD | +0.0069 ± 0.0058 [-0.0017, +0.0151] | 7/9 | +0.0132 ± 0.0068 | -0.0091 ± 0.0039 | -0.0005 ± 0.0041 | 0.5102 → 0.5171 |

**Bootstrap CI95 of Δ pixel AP** (order-a cells; the registered bootstrap is for order a only):

| Dataset | a\|2711 | a\|2712 | a\|2713 |
|---|---|---|---|
| MVTec AD | [+0.033, +0.042] | [+0.022, +0.032] | [+0.035, +0.045] |
| VisA | [+0.009, +0.022] | [+0.017, +0.031] | [+0.022, +0.035] |
| MPDD | [+0.000, +0.019] | [−0.002, +0.015] | [−0.004, +0.016] |

**Registered rule (SPEC §7):**

| Condition | Result |
|---|---|
| Mean Δ pixel AP > 0 on every dataset | ✓ (+0.037 / +0.023 / +0.007) |
| ≥ 2 datasets with Δ > 0 in ≥ 7/9 cells | ✓ (9/9, 9/9, 7/9) |
| Mean Δ image AUROC ≥ −0.005 on every dataset | ✓ (+0.010 / +0.022 / +0.013) |
| Mean Δ forgetting ≤ +0.005 on every dataset | ✓ (−0.024 / −0.011 / −0.009) |

The rule is met, so the outcome is **`COMPRESSION_BENCHMARK_SUPPORTED`**.

**Negative per-class results** (final pixel AP, Q4T − V1, across the 9 cells; class: number of cells negative, worst Δ):
- **MVTec:**
  - zipper: 2 cells, **−0.073**
  - tile: 6 cells, −0.022
  - cable: 2 cells, −0.021
  - leather: 1 cell, −0.014
  - wood: 1 cell, −0.011
  - toothbrush: 2 cells, −0.009
  - carpet: 2 cells, −0.008
  - bottle: 1 cell, −0.002
- **VisA:**
  - macaroni1: 4 cells, **−0.031**
  - capsules: 4 cells, −0.019
  - pcb2: 3 cells, −0.014
  - pipe_fryum: 2 cells, −0.008
  - chewinggum, pcb4, candle: 1 cell each, ≥ −0.005
- **MPDD:**
  - bracket_white: 4 cells, −0.024
  - **connector: 7 of 9 cells**, −0.020
  - bracket_black: 3 cells, −0.012
  - **metal_plate: 9 of 9 cells**, −0.010
  - tubes: 6 cells, −0.006

**What the negatives mean.**
- The primary-cell category gate (G6, −0.03) holds for Q4T at a|2711.
- Over the 27 cells, two classes go beyond −0.03 in at least one cell: zipper (−0.073) and macaroni1 (−0.031).
- MPDD connector and metal_plate are **consistently** slightly negative. On MPDD, V1 already holds about 56 % of U's keys, so int4 distortion is not offset by extra coverage there.

**Effect sizes in context.**
- Q4T's 9-cell means are 0.631 / 0.474 / 0.517, against unbounded U's 0.634 / 0.488 / 0.518 (G3E A2).
- At the same 8 MiB, Q4T recovers **92 %** (MVTec), 62 % (VisA) and 95 % (MPDD) of the V1-to-U gap.

---

## 7. Promotion decision

**Outcome: `COMPRESSION_BENCHMARK_SUPPORTED`** (Q4T).
- This is **not** a promotion.
- RIGEL-CAD v1 remains the official package (`rigel_cad/` unchanged).
- Promotion to v1.1 needs the owner's review of the limitations below.

**Unresolved limitations:**
1. **Selection exposure.** Q4T was identified after the D1 DEV results were seen, on MVTec AD 2 test_public. MVTec AD, VisA and MPDD test sets were all evaluated in earlier project stages. The evidence is benchmark support across 27 cells, with large and consistent effects on MVTec and VisA. It is not an unbiased held-out validation.
2. **Lossy representation.** int4 changes single-token energies substantially: median 15–25 %, nearest key changed for 19–25 % of tokens. The gain comes from coverage (4.8× keys), and small-defect classes can lose (zipper, connector, metal_plate).
3. **Cost.**
   - head latency 3.7×;
   - runtime GPU memory about 4.4×;
   - the serialized `torch.save` file is 2.2 kB above 8 MiB, while the payload fits.
4. **NL framing.** With int4 storage, the fast-only control beats V1 on MVTec. The slow-level claim must compare at a matched key format (Q4T > F4 holds on 3/3 datasets).
5. **MVTec AD 2 is not tested.** On AD 2 test_public, used as DEV earlier, Q4T scored 0.2575 vs V1 0.2379 pixel AP. That is a post-hoc DEV observation, not a confirmation.

## 8. Proposed independent confirmation (not launched)

**No unused external dataset with labels is available locally.**
- `data/` holds MVTec, VisA, MPDD and DTD (DTD is textures, not anomaly detection).
- Real-IAD is access-blocked (NANM-EVAL-01).

**Only genuinely independent check: the MVTec AD 2 private test, scored by the official server.** Its labels have never been seen.

**Proposal (owner decision; owner uploads). Pre-register before generating maps:**
- **Candidate:** Q4T at 8 MiB, the AD 2 stream (alphabetical, seed 2711), the v1 read-out, and the D-THR threshold rule unchanged.
- **Success criterion:** test_private AU-PRO₀.₀₅ ≥ RIGEL-CAD v1's 38.2, i.e. Δ ≥ 0, with test_private_mixed not below 34.0 − 1.0.
- **Submissions:** exactly one.

**Caveat.** On AD 2 test_public, v1 already matches U on AU-PRO₀.₀₅ (0.359 vs 0.358). So AD 2 may be insensitive to key count, and a null result would not refute the MVTec / VisA gains.

---

## 9. Reproducibility

```bash
PY=<python env>
$PY -B -m pytest -q -p no:cacheprovider rigel_cad/tests/test_unit.py exps/khang/rigel_q8/test_q8.py   # 18 passed
$PY -B -m exps.khang.rigel_cc01.run audit                       # AUDIT.json (CPU + MPDD restore on GPU)
for ds in mpdd mvtec visa; do
  $PY -B -m exps.khang.rigel_cc01.run stream  $ds               # 7 arms, order a, seed 2711 (GPU)
  $PY -B -m exps.khang.rigel_cc01.run metrics $ds               # CPU, registered bootstrap
done
$PY -B -m exps.khang.rigel_cc01.run gate                        # GATE.json
for ds in mpdd mvtec visa; do for o in a b c; do for s in 2711 2712 2713; do
  [ "$o$s" = a2711 ] && continue
  $PY -B -m exps.khang.rigel_cc01.run stream  $ds $o $s V1,Q4T
  $PY -B -m exps.khang.rigel_cc01.run metrics $ds $o $s
done; done; done
$PY -B -m exps.khang.rigel_cc01.robust                          # ROBUST.json
```

**Compute.**
- Primary cell: about 0.65 GPU-h plus 0.9 h CPU metrics.
- Robustness: about 1.6 GPU-h, including the new s2712 / s2713 fits, plus CPU metrics.

**Hashes** (sha256, first 16 hex):

| File | sha256 |
|---|---|
| `exps/khang/rigel_cc01/SPEC.md` | f1a26f661e4020e8 (full hash in §1) |
| `exps/khang/rigel_cc01/cc.py` | 314d5faefaf9e20c |
| `exps/khang/rigel_cc01/run.py` | 4cc0ed563d8dc227 |
| `exps/khang/rigel_cc01/robust.py` | a24f8700a579652a |
| `exps/khang/rigel_q8/q8.py` | 3d862fa284ba5067 |
| `results/hope_cad/rigel_cc01/AUDIT.json` | 88ccbb9c9d75ee1b |
| `results/hope_cad/rigel_cc01/GATE.json` | 41cf4d4ea9a9d6af |
| `results/hope_cad/rigel_cc01/ROBUST.json` | 1648366ba07247c4 |
| `STREAM_{mvtec,visa,mpdd}_a2711.json` | 12b40722d3ee1aef / f0d32ccaff42364b / f16264ca2ccb339b |
| `METRICS_{mvtec,visa,mpdd}_a2711.json` | c4bb87d039dd10ea / 916a8c3bb5ced263 / 705ac8d554c32ffe |

The hashes of the locked references read for parity are written inside `ROBUST.json` (`v1_parity_locked[*].sha256`) and `METRICS_*_a2711.json` (`v1_metric_parity_locked.sha256`).

---
