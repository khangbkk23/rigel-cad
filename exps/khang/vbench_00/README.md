# exps/khang/vbench_00/

## Module notes

Original module documentation, moved here so the source files stay short.

### `exps/khang/vbench_00/run.py`

```text
VBENCH-00: one-shot full-VisA benchmark of the fixed hard-patch detector F, paper protocol (protocols/task_vbench_00.md).

12 VisA tasks (alphabetical), all 1cls train normals, all 2,162 official test images. Configuration F is frozen
before any VisA test access and independent of TCS-00: gamma 2.1, lambda 0, warm rank-8 LoRA, 300 steps per task,
seed 2711, bf16 lite (if normal-only fidelity passes), A1 readout, task-free min over experts.
Reported on the full test set (paper protocol) and on VisA-FINAL only (DEV excluded).

    python -B -m exps.khang.vbench_00.run extract
    python -B -m exps.khang.vbench_00.run lock
    python -B -m exps.khang.vbench_00.run execute --owner-authorized
```
