# exps/khang/nanm_nl_02/

## Module notes

Original module documentation, moved here so the source files stay short.

### `exps/khang/nanm_nl_02/run.py`

```text
NANM-NL-02 Stage 0 driver. Registration: protocols/task_nanm_nl_02_stage0.md (frozen; hash-locked).

    python -B -m exps.khang.nanm_nl_02.run audit     # selection, roles, custody, storage; SELECTED tensors are never decoded
    python -B -m exps.khang.nanm_nl_02.run phase0a   # DESIGN-only: mechanical checks, U, hyperparameters -> DESIGN_SELECTION.json
    python -B -m exps.khang.nanm_nl_02.run lock      # immutable registration / source / data hash lock (create-exclusive)
    python -B -m exps.khang.nanm_nl_02.run phase0b   # refuses unless PHASE0B_AUTHORIZED exists and the lock verifies

Writes only results/hope_cad/nanm_nl_02/ (E:). Reads the NANM-REPRO-01 train caches on K: read-only (mmap).
Canonical G3 (nanm/, exps/khang/bench_g3) is called, never modified; historical G3 states are never opened.
```
