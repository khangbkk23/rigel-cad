# exps/khang/bench_g3/

## Module notes

Original module documentation, moved here so the source files stay short.

### `exps/khang/bench_g3/run.py`

```text
BENCH-G3: one-shot confirmation benchmark of the frozen G3 (protocols/task_bench_g3.md). No training.

PREP (normal-only; no test image, mask or label of a confirmation cohort is opened):
    python -B -m exps.khang.bench_g3.run custody        # MPDD manifest: paths, file hashes, layout, duplicates, counts
    python -B -m exps.khang.bench_g3.run extract_train  # MPDD train/good tokens (fp32 encoder, identical to VBENCH-00)
    python -B -m exps.khang.bench_g3.run normal         # banks + statistics for every dataset x seed
    python -B -m exps.khang.bench_g3.run parity         # VisA-DEV (consumed) parity with sealed R2b
    python -B -m exps.khang.bench_g3.run cost           # latency (train/good) + per-task update cost
    python -B -m exps.khang.bench_g3.run seal_prep
BENCH (after the task file is LOCKED):
    python -B -m exps.khang.bench_g3.run lock
    python -B -m exps.khang.bench_g3.run extract_test   # test tokens (images only)
    python -B -m exps.khang.bench_g3.run score          # stage-wise energies (no label read)
    python -B -m exps.khang.bench_g3.run metrics        # labels / masks opened once -> RESULT.json, FINAL_SEAL.json
```
