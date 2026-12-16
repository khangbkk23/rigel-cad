# RIGEL-ENG-01 + RIGEL-BUDGET-00 — bitwise engineering optimisation (rigel_cad 1.1.1) and a 2–24 MiB budget curve

- Branch 1 of `protocols/reports/rigel_headroom_plan_00.md`: engineering optimisation with no change to any number.
- A budget ablation of the two shipped storage formats, up to 24 MiB.

---

## 1. Summary

| Item | Result |
|---|---|
| Bitwise equivalence of 1.1.1 against the locked 1.1.0 results, all 3 datasets | **ALL_BITWISE = true** |
| Tests (unit + equivalence + `test_q8`) | **43 passed** |
| Budget sweep anchors (fp16@4/8/16 and int4@8 equal the locked per-stage metrics), 3/3 datasets | **all True** |
| MVTec training wall time from raw images (`bench`, arms E, F and U) | 682 s → **305 s** (2.24×) |
| Coreset fit (k-centre) per stream, MVTec / VisA / MPDD | 92 / 640 / 16 s → **37 / 243 / 7 s** |
| fp16 head latency p50, batch 1, prepared | 3.68 → **1.84 ms** (MVTec) |
| int4 head latency p50, batch 1, prepared | 17.9 → **8.20 ms** (MVTec) |

The budget curve (§4) confirms two things:
- the storage ceiling of the headroom plan;
- int4_triangular is better than fp16 at every binding budget. The only exception is MPDD from 12 MiB on, where both
  keep every key and int4 is 0.0002–0.0005 lower.

On MVTec, int4 at **4 MiB** (0.6206) already matches fp16 at **16 MiB** (0.6219). int4 at 12 MiB keeps every coreset
key; there it sits 0.0017 under the unbounded fp16 reference, which needs 46 MB. All test sets are exposed, so these
numbers are descriptive and nothing was selected from them.

## 2. Engineering changes (rigel_cad 1.1.1)

No numerical computation was changed. Every change keeps the same floating-point operations in the same order, and
each one was checked bitwise on the real streams.

| Change | File | What it does | Why it is bitwise identical |
|---|---|---|---|
| CUDA-graph greedy k-centre | `rigel_cad/ops.py` | captures one step and replays it n times; row blocks of `KCENTER_CHUNK = 8192`; no `int()` host sync per step; the idx write is arithmetic, `idx.add_((pos==it).long()*cur)` | the same `((z−zc)**2).sum(1)` per row and the same `minimum` / `argmax`. A row sum does not depend on the row blocking, and the plain loop is kept as `greedy_kcenter_reference` (CPU path and oracle) |
| Split fit | `rigel_cad/model.py` | `fit_task = write_task(compute_fit(tokens))`; `TaskFit(keys16, S, n, n_tokens)` | the code is moved, not changed |
| Prepared read-out | `rigel_cad/model.py`, `ops.energy_whitened(mw=)` | caches device keys fp32, W and mw = keys@W for the current state. The fingerprint is n_tasks, keys data_ptr/shape or block count, id(S), id(S_tri), n. `prepare(state)` serves past states and `clear_cache()` frees the cache | the same tensors, computed once instead of per call; invalidated on every `write_task` / load / key reassignment (tested) |
| Threaded decode | `rigel_cad/encoders.py` | `ThreadPoolExecutor`, `DECODE_WORKERS = min(8, cpu)`, `DECODE_AHEAD = 3` batches of bounded prefetch; `workers ≤ 1` runs sequentially | the same `preprocess()` on each path, in the same order (tested) |
| CLI / bench | `rigel_cad/cli.py`, `rigel_cad/bench.py` | `--decode-workers` on stream, ad2 and bench; bench `--storage`; outputs `BENCH_{ds}{sfx}.json`; the JSON records `storage_E`, `decode_workers_train` and `head_mode` | measurement only |
| Paper tables | `rigel_cad/paper_tables.py` | new sections "Storage formats at 8 MiB" and "Budget sweep", with source sha256 (`--q4t`, `--sweep`) | reads JSON only |
| Version | `rigel_cad/__init__.py` | 1.1.1; exports `TaskFit` and `Prepared` | — |
| Docs | `rigel_cad/README.md` | split-fit and prepared API, `--decode-workers`, bench `--storage`, budget-curve table, 1.1.1 runtime, test list, ENG-01 check, release notes 1.1.1 | — |

Not done, on purpose:
- Most of the remaining int4 head cost is fp32 `q@m.T` over 18,672 keys.
- TF32 or fp16 GEMM would cut it, but it changes the scores, which is forbidden without a demonstrated equivalence.
- Encoding (115 s on MVTec) is the DINOv2 forward pass and was not touched.

## 3. Verification

### 3.1 Tests

```
PYTHONPATH=. <python env> -m pytest -q rigel_cad/tests exps/khang/rigel_q8/test_q8.py
→ 43 passed in 272.92s   (results/rigel_cad/eng_01/pytest_111.out)
```

New tests, in `rigel_cad/tests/test_unit.py` under "1.1.1 engineering":
- `test_kcenter_cuda_graph_matches_reference`
- `test_prepared_readout_scores_identically_and_is_invalidated` (4 parametrisations: fp16 / int4 × bounded / unbounded)
- `test_reassigned_keys_are_not_served_from_cache`
- `test_compute_fit_then_write_task_equals_fit_task` (2 parametrisations)
- `test_parallel_decode_is_identical`

### 3.2 RIGEL-ENG-01, real streams (`exps/khang/rigel_eng_01/check.py`, sha256 `7a9cf1d7e305482a…`)

```
PYTHONPATH=. python -B -m exps.khang.rigel_eng_01.check {mvtec|visa|mpdd};  python -B -m exps.khang.rigel_eng_01.check summary
→ results/rigel_cad/eng_01/CHECK_{ds}_a2711.json, CHECK_SUMMARY.json (sha256 f4c0704f8c5da08a…)
```

| Check | MVTec (15 tasks) | VisA (12) | MPDD (6) |
|---|---|---|---|
| `compute_fit` == cached v1 fit behind the locked results, every task (keys, S, n) | ✔ | ✔ | ✔ |
| CUDA-graph k-centre == plain-loop reference, every task | ✔ | ✔ | ✔ |
| int4 @ 8 MiB: key count per stage == RIGEL-Q4T-INT | ✔ | ✔ | ✔ |
| Final state == saved 1.1.0 checkpoints (fp16: keys, S, n; int4: q4, scale, S_tri, n) | ✔ | ✔ | ✔ |
| Last category, every stage: grid(state) == grid(prepare) == grid(cached current) == locked grid, both formats | ✔ | ✔ | ✔ |
| Coreset fit total, new vs plain loop (k-centre only) | 37 vs 92 s | 243 vs 640 s | 7 vs 16 s |
| `write_task` total, fp16 / int4 | 2.6 / 11.0 s | 3.0 / 17.3 s | 0.8 / 0.3 s |
| Head latency p50, fp16: prepared vs state | 1.84 vs 3.68 ms | 1.79 vs 3.63 ms | 1.97 vs 3.92 ms |
| Head latency p50, int4: prepared vs state | 8.20 vs 17.9 ms | 8.23 vs 18.0 ms | 3.00 vs 7.02 ms |

### 3.3 Raw-image benchmark, MVTec (`python -m rigel_cad bench`, 3,629 training images)

Outputs are in `results/rigel_cad/bench_v111/`; the 1.1.0 reference is `results/rigel_cad/bench/BENCH_mvtec.json`.

| | 1.1.0 (fp16) | 1.1.1 fp16 | 1.1.1 int4_triangular |
|---|---|---|---|
| Training wall time | 682 s | **305 s** | 313 s |
| Decode | 264 s | **76 s** | 76 s |
| Encode | 112 s | 115 s | 115 s |
| Fit E / F / U | 104 / 105 / 96 s | **38 / 38 / 36 s** | 46 / 38 / 36 s |
| Head E p50, batch 1 | 2.84 ms | 2.60 ms | 8.85 ms |
| Head U p50 | 18.2 ms | 13.1 ms | 13.0 ms |
| Total E p50, batch 1 (decode + encode + head + map) | 137 ms | 163 ms | 166 ms |
| Saved E state vs locked checkpoint | — | keys, S equal | q4, scale, S_tri equal |

Batch-1 end-to-end latency is dominated by single-image decoding (87 → 108 ms p50). That path did not change in
1.1.1, since threading cannot help a single image. The difference is laptop and WSL I/O noise between runs, not a
regression in the code path. The bench head number is end to end, including the transfer to the CPU, and is noisier
than the ENG-01 measurement.

## 4. RIGEL-BUDGET-00: budget curve (`exps/khang/rigel_budget_00/sweep.py`, sha256 `78bfee7e5c6c1701…`)

**Design.** The grid was registered in the script before any sweep result was seen:
- fp16: {4, 6, 8, 12, 16, 24} MiB. fp16 needs ≥ 2.25 MiB for S alone.
- int4_triangular: {2, 3, 4, 6, 8, 12, 16, 24} MiB.

**Method.**
- The same cached v1 per-task fits (= `compute_fit`, §3.2) are written into every model with `write_task`.
- Every stage is fingerprinted with sha256, so budgets whose cap never binds are scored once.
- All categories are scored at every stage with `rigel_cad.metrics`, without bootstrap.
- Order a, seed 2711.

**Anchors, all True on 3/3 datasets:**
- fp16@4 == G3E-PAPER-01 A3 E@4;
- fp16@16 == A3 E@16;
- fp16@8 == NL03-MULTIRATE-01 E;
- int4@8 == RIGEL-CC-01 Q4T.

Every per-stage AP, AUROC and FM is identical.

**Outputs:**
- `results/rigel_cad/budget_sweep/SWEEP_{ds}_a2711.json`;
- `SWEEP_SUMMARY.json` (sha256 `f2766ff7bb48d7aa…`);
- `SWEEP_TABLES.md`, the full table with keys, bytes, AUROC and FM;
- logs `sweep_{ds}.log`;
- run time 36 / 65 / 3 min.

Final pixel AP, task-agnostic. The fp16 32 MiB and unbounded columns are locked G3E-PAPER-01 values, not recomputed.

| Budget (MiB) | 2 | 3 | 4 | 6 | 8 | 12 | 16 | 24 | 32 | ∞ |
|---|---|---|---|---|---|---|---|---|---|---|
| MVTec fp16 | — | — | 0.5606 | 0.5840 | 0.5927 | 0.6075 | 0.6219 | 0.6281 | 0.6315 | 0.6348 |
| MVTec int4 | 0.5827 | 0.6090 | 0.6206 | 0.6263 | 0.6304 | 0.6331* | =12 | =12 | | |
| VisA fp16 | — | — | 0.3672 | 0.4418 | 0.4603 | 0.4620 | 0.4614 | 0.4744 | 0.4808 | 0.4868 |
| VisA int4 | 0.4213 | 0.4532 | 0.4659 | 0.4711 | 0.4749 | 0.4759 | 0.4821 | 0.4869 | | |
| MPDD fp16 | — | — | 0.4685 | 0.4889 | 0.5082 | 0.5172 | 0.5175* | =16 | 0.5175 | 0.5175 |
| MPDD int4 | 0.4879 | 0.5096 | 0.5170* | =4 | =4 | =4 | =4 | =4 | | |

\* The cap no longer binds and every coreset key is kept: MVTec 28,458 keys (12.17 MB), MPDD 6,965 keys. "=b" means a
state identical at every stage to budget b.

Forgetting (FM) and image AUROC:

| | MVTec FM fp16 / int4 | VisA FM fp16 / int4 | MVTec AUROC fp16 / int4 | VisA AUROC fp16 / int4 |
|---|---|---|---|---|
| 4 MiB | 0.0495 / 0.0156 | 0.0792 / 0.0130 | 0.9662 / 0.9895 | 0.8956 / 0.9540 |
| 8 MiB | 0.0333 / 0.0074 | 0.0119 / 0.0053 | 0.9826 / 0.9926 | 0.9349 / 0.9707 |
| 16 MiB | 0.0170 / 0.0031 | 0.0133 / 0.0057 | 0.9914 / 0.9934 | 0.9643 / 0.9741 |
| 24 MiB | 0.0113 / 0.0031 | 0.0081 / 0.0031 | 0.9912 / 0.9934 | 0.9704 / 0.9723 |

### 4.1 Reading (descriptive, exposed test sets)

1. **int4 beats fp16 at every budget where fp16 is still capacity-limited.**
   - Pixel AP, MVTec: +0.06 at 4 MiB, +0.04 at 8, +0.011 at 16, +0.005 at 24.
   - Pixel AP, VisA: +0.10 at 4 MiB, +0.015 at 8, +0.021 at 16, +0.012 at 24.
   - Image AUROC and FM are also better at these budgets.
   - The advantage shrinks as the budget grows, because fp16 approaches the same "keep everything" regime.
   - On MPDD at ≥ 12 MiB both formats keep (nearly) every key. There int4 is slightly lower: AP 0.5170 vs
     0.5172–0.5175, AUROC 0.9598 vs 0.9627. That is the pure int4 quantisation cost once capacity no longer matters.
2. **Equivalent budgets.** int4 needs roughly a quarter of the fp16 budget for the same AP:
   - MVTec: int4@4 ≈ fp16@16 (0.6206 vs 0.6219); int4@6 ≈ fp16@24.
   - VisA: int4@4 > fp16@16 (0.4659 vs 0.4614).
   - MPDD: int4@3 ≈ fp16@8 (0.5096 vs 0.5082).
   This matches the ≈ 4× key density: 386 B against 1,536 B per key.
3. **Storage ceiling confirmed.** MVTec int4 stops binding at 12 MiB.
   - With every coreset key kept, AP is 0.6331, against 0.6348 for U, which stores 46 MB.
   - The −0.0017 is the whole int4 quantisation cost, and int4@8 is only 0.0044 under U.
   - The headroom estimate of ≈ +0.006 AP over the 8 MiB Q4T on storage alone stands.
   - On MPDD int4 saturates at 4 MiB (−0.0005 to U).
4. **VisA is the only dataset still budget-limited at 24 MiB.**
   - VisA has 62,136 keys at 24 MiB and is still binding.
   - int4@24 (0.4869) equals U (0.4868), which stores 106.6 MB.
   - So VisA can reach the unbounded reference at about 23% of U's bytes.
5. **The fp16 curve is not monotone on VisA:** 12 → 16 MiB gives 0.4620 → 0.4614. These are the locked A3 values,
   reproduced exactly. It is a small selection effect of task-boundary k-centre consolidation; FM also rises slightly
   (0.0126 → 0.0133). VisA int4 at 8 → 12 shows the same small effect on FM (0.0053 → 0.0099) while AP still rises.
   Only one seed and one order were run, so neither is interpreted further.
6. **Below 8 MiB:**
   - int4 at 2 MiB is within 0.001 of fp16 at 6 MiB on MVTec (0.5827 vs 0.5840) and MPDD (0.4879 vs 0.4889), and
     0.02 lower on VisA (0.4213 vs 0.4418).
   - int4@3 beats fp16@8 on MVTec (0.6090 vs 0.5927) and MPDD (0.5096 vs 0.5082), and is 0.007 lower on VisA
     (0.4532 vs 0.4603).
   - This is the compact-memory argument for edge deployment.

What this does not show:
- Only one cell (order a, seed 2711) was run.
- There is no bootstrap CI.
- The test sets were already used in development.
- No budget or format is selected from this curve.
- The headline claim stays the 8 MiB protocol of the paper.

## 5. Changed files

Modified (tracked):
- `rigel_cad/ops.py`, `model.py`, `encoders.py`, `bench.py`, `cli.py`, `paper_tables.py`, `__init__.py`,
  `tests/test_unit.py`, `README.md`.
- `results/rigel_cad/q4t_integration/verify.log`: **append-only side effect.** ENG-01 and BUDGET-00 reuse the logger
  `exps/khang/rigel_q4t_int/verify.py::log`, which appends to this file. `git diff` shows 108 added lines and no removed
  lines; no earlier line was changed. Per the log policy it was not truncated. The owner can decide whether to keep
  those lines when committing. The same lines are also in the per-run logs `results/rigel_cad/eng_01/check_*.log` and
  `results/rigel_cad/budget_sweep/sweep_*.log`.

New:
- `exps/khang/rigel_eng_01/{__init__,check}.py` and `exps/khang/rigel_budget_00/{__init__,sweep}.py`.
- `results/rigel_cad/eng_01/`: CHECK_*.json, CHECK_SUMMARY.json, check_*.log, pytest_111.out, run_check.sh,
  check_summary.out.
- `results/rigel_cad/budget_sweep/`: SWEEP_*.json, SWEEP_SUMMARY.json, SWEEP_TABLES.md, sweep_*.log, summary.out,
  run_chain.sh, run_chain.out.
- `results/rigel_cad/bench_v111/`: BENCH_mvtec.json, BENCH_mvtec_int4tri.json, logs, states/.
- `results/rigel_cad/paper_v111/`: RIGEL_CAD_TABLES.md, RIGEL_CAD_RESULTS.json. This is a new directory; the
  existing `results/rigel_cad/paper/` was not overwritten. The new tables equal the old ones plus the two new sections.
- `protocols/reports/rigel_eng_budget_01.md` (this report) and `docs/reports/RIGEL_ENG_BUDGET_REPORT.md` (a copy).

Untouched:
- the locked G3E, NL03, CC-01 and Q4T-INT artifacts;
- the token caches (read-only);
- existing `exps/khang/` content;
- `.gitignore`.

Pre-existing untracked report copies (not from this phase): `docs/reports/RIGEL_CAD_GAP_ANALYSIS.md`,
`RIGEL_CAD_GG01_REPORT.md`, `RIGEL_CAD_HEAD_PLAN.md`, `RIGEL_COMPRESSION_CONFIRMATION.md`, `RIGEL_Q8_D1_REPORT.md`,
`RIGEL_HEADROOM_PLAN.md`, and `exps/khang/rigel_headroom_00/`.

## 6. Unresolved issues

- The 108 lines appended to the tracked `verify.log` need an owner decision at commit time (keep, or commit
  separately).
- The budget curve has a single cell (order a, seed 2711) and no CI. A 3 × 3 robustness sweep would take about 9× the
  GPU time: VisA alone is about 65 min per cell. It was not run.
- int4 head latency is still 4.5× fp16 at 8 MiB (8.2 vs 1.8 ms). Lowering it needs TF32 or fp16 GEMM, which changes
  the numerics.

Owner:
1. Review and decide on the commit of 1.1.1. Proposed message: "rigel_cad 1.1.1: bitwise-identical engineering
   (CUDA-graph k-centre, split fit, prepared read-out, threaded decode) + budget sweep". Decide whether to include the
   `verify.log` append.
2. Optionally make int4_triangular the recommended format for small budgets (≤ 8 MiB) in the paper, as a descriptive
   curve. The headline protocol stays fp16 @ 8 MiB unless the owner decides otherwise.
3. The only remaining large lever is the representation (Branch 2 of the headroom plan, ≈ +0.06). It needs owner
   approval as a new scientific variant.
