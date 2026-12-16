# exps/khang/nanm_eval_01/

## Module notes

Original module documentation, moved here so the source files stay short.

### `exps/khang/nanm_eval_01/mvtec.py`

```text
NANM-EVAL-01 amendment A1 (MVTec AD, owner GO 2026-11-23): MVTec AD (15) under the locked EVAL-01 protocol.

Registration: protocols/task_nanm_eval_01_amendment_a1_mvtec.md (registration §R10 executed).
Nothing in the locked EVAL-01 code is edited. This module
  1. binds the canonical BENCH-G3 oracle to an MVTec dataset key ('mvtec') whose layout is the MPDD/MVTec layout
     already handled by the oracle (CD._mvtec + K.normal_partition), with K: caches under $EVAL01_CACHE/mvtec;
  2. runs the oracle's own PREP phases for MVTec (encoder extraction, `_normal_ds`, canonical `score`), so the
     canonical G3 / A0b / G1b / E-full grids exist as the Stage-A parity reference (as REPRO-01 grids do for MPDD/VisA);
  3. drives the LOCKED exps.khang.nanm_eval_01.run phases (states / score / metrics / latency) and summary unchanged, with
     U.OUT / U.CACHE / U.EXEC_DATASETS / U.bind rebound to the amendment locations.

    python -B -m exps.khang.nanm_eval_01.mvtec <phase>
      lock | custody | extract | normal | canonical | states | score <t> | metrics <t> | gate | latency | summary | combine
```

### `exps/khang/nanm_eval_01/run.py`

```text
NANM-EVAL-01 driver (registration: protocols/task_nanm_eval_01_registration.md; hash-locked by `lock`).

    python -B -m exps.khang.nanm_eval_01.audit                 # SOURCE_AUDIT.json (done before the lock)
    python -B -m exps.khang.nanm_eval_01.run lock              # PREREG_LOCK.json (create-exclusive)
    python -B -m exps.khang.nanm_eval_01.run states            # extended per-task states (GPU) -> K:
    python -B -m exps.khang.nanm_eval_01.run score  <tier>     # grids (GPU) -> K:; Stage-A grid parity in order-a cells
    python -B -m exps.khang.nanm_eval_01.run metrics <tier>    # oracle metrics (CPU pool) -> E: METRICS_<ds>_<tier>.json
    python -B -m exps.khang.nanm_eval_01.run latency           # retrieval latency (GPU, normal FIT queries only)
    python -B -m exps.khang.nanm_eval_01.run summary           # all registered JSON outputs + VERDICT.json

Only MPDD and VisA (verified G3 caches) are executable; MVTec AD / Real-IAD stop at the owner GO gate.
```
