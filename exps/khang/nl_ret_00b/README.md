# exps/khang/nl_ret_00b/

## Module notes

Original module documentation, moved here so the source files stay short.

### `exps/khang/nl_ret_00b/core.py`

```text
NL-RET-00B core: exact, memory-bounded native AP primitives (pure NumPy; no I/O).

AP definition = sklearn.metrics.average_precision_score (non-interpolated, tied scores grouped):
    AP = sum_k (R_k - R_{k-1}) * P_k over descending distinct thresholds.
Only thresholds that contain at least one positive change recall, so with positives P and negatives N
    AP(P, N) = (1/|P|) * sum_{u in uniq(P) desc} cnt_P(u) * TP(>=u) / (TP(>=u) + FP(>=u)),
where FP(>=u) counts negatives with score >= u (ties grouped). Negatives are kept as ascending-sorted arrays
(possibly several disjoint parts, e.g. test/good pixels and anomalous-image background) and counted with
searchsorted, so P and N may come from *different* model states (the factorial cells) without materialising a
merged array.
```

### `exps/khang/nl_ret_00b/decomp.py`

```text
NL-RET-00B: native anomaly-discrimination decomposition (acquisition -> stage 15), memory-bounded, CPU only.

Reads only sealed score maps and official masks. Forensic / BENCHMARK_DESCRIPTIVE (MVTec historically exposed).

  lock       AUDIT_LOCK.json + INPUT_MANIFEST.json (hashes, sources, frozen signature/verdict rules) - before any
             new ground-truth statistic
  parity     PARITY.json: exact AP(P_A,N_A), AP(P_F,N_F) for screw/cable/transistor/grid/bottle (seed 2711, ID and
             FS_B) vs sealed M1/M4 values, plus the canonical exact_ap on one category
  run        all 15 categories x 3 seeds x {ID, FS_B}; appends CELLS.jsonl (resumable)
  transitions  factorial at the largest sealed-AP stage-to-stage drop (screw/transistor/cable/capsule) where both
             stage maps exist on the full test set
  summarize  CATEGORY_MECHANISM_MATRIX.csv, SCORE_DISTRIBUTIONS.json, FACTORIAL_AP_DECOMPOSITION.json,
             WITHIN_CROSS_IMAGE_ANALYSIS.json, STATISTICAL_SUMMARY.json, MEMORY_PROFILE.json, VERDICT.json

  PYTHONPATH=$PWD CUDA_VISIBLE_DEVICES= python -m exps.khang.nl_ret_00b.decomp <cmd>
```

### `exps/khang/nl_ret_00b/early.py`

```text
NL-RET-00B addendum (owner-authorised, about 10 GPU-min): full-test R15 maps at stages 2-6 and the complete
stage-by-stage native trajectory.

  lock     EARLY_LOCK.json: source hashes, authorisation, cells (before any prediction or new mask statistic)
  predict  label-free R_D maps for every category acquired by stage s, s = 1..6, from the SHA-verified R15
           checkpoints (stage == acquisition cells reproduce the sealed M1 acq maps -> label-free parity)
  seal     EARLY_SEAL.json: completeness, hashes, acq parity (max |diff| <= 1e-3, the M1 rule)
  traj     CPU: exact native AP + positive/negative factorial for every consecutive stage transition, every
           category, 3 seeds, ID (stages a(c)..15) and FS_B (shared R15 states up to stage 6, own states 7..15)
           -> TRAJECTORY.jsonl (resumable) -> STAGE_TRAJECTORY.json

  PYTHONPATH=$PWD python -m exps.khang.nl_ret_00b.early <cmd>
```
