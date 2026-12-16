# exps/khang/nanm_r2b/

## Module notes

Original module documentation, moved here so the source files stay short.

### `exps/khang/nanm_r2b/run.py`

```text
NANM-R2b: robustness of the two-level residual-geometry memory (G3). No training.

Pre-registration: protocols/task_nanm_r2b_robustness.md.

    python -B -m exps.khang.nanm_r2b.run lock
    python -B -m exps.khang.nanm_r2b.run stats     # normal-only residual statistics (2 %, full LOO-image), per task
    python -B -m exps.khang.nanm_r2b.run mvtec     # MVTec grids: 2 %, full, two extra orders
    python -B -m exps.khang.nanm_r2b.run visa      # VisA-DEV grids at 1 %
    python -B -m exps.khang.nanm_r2b.run metrics   # one-shot decision
```
