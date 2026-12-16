# exps/khang/nanm_dyn_00/

## Module notes

Original module documentation, moved here so the source files stay short.

### `exps/khang/nanm_dyn_00/stress.py`

```text
NANM-DYN-00: normal-only bounded-memory stress test (registration protocols/task_nanm_dyn_00.md).

    export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2
    python -B -m exps.khang.nanm_dyn_00.stress validate_c2          # CPU: incremental CADIC rule == local reference
    python -B -m exps.khang.nanm_dyn_00.stress extract_mvtec        # nanm encoder, MVTec train/good tokens
    python -B -m exps.khang.nanm_dyn_00.stress prep                 # per-unit candidates, S_u, EVAL queries, FIT fp16
    python -B -m exps.khang.nanm_dyn_00.stress run STREAM MIB       # arms C0/C1/C2/C3, all stages, E and W geometry
    python -B -m exps.khang.nanm_dyn_00.stress analyze              # registered gates and verdict
No anomaly label, mask or test image is read. nanm/ is used read-only.
```
