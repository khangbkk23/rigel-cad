# exps/khang/tcs_00/

## Module notes

Original module documentation, moved here so the source files stay short.

### `exps/khang/tcs_00/run.py`

```text
TCS-00 E0: per-task surprise headroom gate on VisA (protocols/task_tcs_00.md).

Necessary-condition test for a task-conditional surprise exponent. Constant gamma in {1,2,3} x seeds {2711,2712}
-> 6 chains of the 12 VisA tasks. Each chain is the F detector (warm rank-8 LoRA, lambda 0, surprise-weighted patch
loss via exps.khang.hope_s_01.run.acquire(learn=False), bf16 lite + A1 readout, task-free min over experts).
Evaluation uses VisA-DEV only, after every chain is sealed. VisA-FINAL and MVTec are never opened.

    python -B -m exps.khang.tcs_00.run extract     # VisA train normals only
    python -B -m exps.khang.tcs_00.run lock
    python -B -m exps.khang.tcs_00.run smoke --owner-authorized
    python -B -m exps.khang.tcs_00.run execute --owner-authorized
```
