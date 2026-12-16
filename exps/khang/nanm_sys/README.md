# exps/khang/nanm_sys/

## Module notes

Original module documentation, moved here so the source files stay short.

### `exps/khang/nanm_sys/final.py`

```text
NANM-SYS-FINAL harness: P5 continuation on real data, P6 score/metric parity, P7 profiling (no optimisation).

All GPU work on physical GPU 2 (CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2; bus 0x41 asserted).
The harness may import both nanm and the unchanged oracle; nanm never imports the oracle.
Phases (see protocols/task_nanm_sys_01.md §19):
    p5a DS ARM SEED                 uninterrupted run, one checkpoint generation per boundary (A)
    p5b DS ARM SEED START STOP      fresh-process segment of the restart chain (B)
    p5cmp                           A vs B (bitwise) and A vs oracle normal_runA
    encoder                         nanm encoder on all train + test images vs oracle tokens; MPDD test tokens (oracle)
    oscore DS SEED                  oracle-here grids (G3, G3@C) from normal_runA
    nscore DS SEED                  nanm grids from A checkpoints + readout parity vs oracle readout functions
    metrics DS SRC                  sealed metric functions on SRC in {oracle, nanm}
    mcmp                            metric parity (A: nanm vs oracle-here; B: oracle-here vs sealed, descriptive)
    profile                         P7 measurements
```

### `exps/khang/nanm_sys/regen.py`

```text
NANM-SYS-01 R1/R2: regenerate missing producer artifacts with the UNCHANGED BENCH-G3 oracle.

Owner authorization 2026-11-20 (R1 approved, R2 conditional on R1 PASS, R3 deferred). Registration:
protocols/task_nanm_sys_01.md section 17. This harness only orchestrates: every scientific operation is a call into
the sealed, hash-locked `exps.khang.bench_g3.run` (G) and its imports. Module attributes of G are rebound IN-PROCESS ONLY so
that nothing is read from or written to the sealed result/cache namespaces. No label, mask or label column is read.

Run with (GPU 0 is forbidden; the harness checks the PCI bus):
    export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2
    python -B -m exps.khang.nanm_sys.regen preflight
    python -B -m exps.khang.nanm_sys.regen extract_train
    python -B -m exps.khang.nanm_sys.regen encoder_check
    python -B -m exps.khang.nanm_sys.regen normal --run A        # then --run B (separate process)
    python -B -m exps.khang.nanm_sys.regen compare_r1
    python -B -m exps.khang.nanm_sys.regen extract_test          # R2, only after R1 PASS
    python -B -m exps.khang.nanm_sys.regen score --seed 2711     # then 2712, 2713 within caps
    python -B -m exps.khang.nanm_sys.regen compare_r2
```
