# exps/khang/nanm_r1/

## Module notes

Original module documentation, moved here so the source files stay short.

### `exps/khang/nanm_r1/run.py`

```text
NANM-R1: bytes-quality frontier of task-free normal memory on the same B/14 tokens (no training).

Pre-registration: protocols/task_nanm_r1_memory_frontier.md (owner authorised 2026-11-19).

    python -B -m exps.khang.nanm_r1.run lock
    python -B -m exps.khang.nanm_r1.run coresets   # MVTec, normal-only
    python -B -m exps.khang.nanm_r1.run score      # MVTec kNN distances (per task; prefix applied at use)
    python -B -m exps.khang.nanm_r1.run visa       # VisA normal-only memory + DEV/EVAL distances + F EVAL grids
    python -B -m exps.khang.nanm_r1.run metrics    # one-shot decision
```
