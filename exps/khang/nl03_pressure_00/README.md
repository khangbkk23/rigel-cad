# exps/khang/nl03_pressure_00/

## Module notes

Original module documentation, moved here so the source files stay short.

### `exps/khang/nl03_pressure_00/run.py`

```text
NL03-MEMORY-PRESSURE-00 driver (registration: protocols/task_nl03_pressure_00_registration.md).

export PYTHONPATH=$PWD CUDA_VISIBLE_DEVICES=0
python -B -m exps.khang.nl03_pressure_00.run tests          # pytest T1-T6 -> TESTS.json (GPU: T1 parity)
python -B -m exps.khang.nl03_pressure_00.run lock           # PREREG_LOCK.json (create-exclusive)
python -B -m exps.khang.nl03_pressure_00.run cover_prep     # CREDIT-role coverage queries -> K:
python -B -m exps.khang.nl03_pressure_00.run smoke          # MPDD a|2711, all arms @ 4 MiB: score + metrics -> SMOKE.json
python -B -m exps.khang.nl03_pressure_00.run project        # PROJECTION.json; exit 4 if projected GPU wall > ceiling
python -B -m exps.khang.nl03_pressure_00.run score <tier>   # grids + eviction logs + coverage (GPU); budget stop
python -B -m exps.khang.nl03_pressure_00.run metrics <tier> # CPU pool
python -B -m exps.khang.nl03_pressure_00.run summary        # RESULTS.json + VERDICT.json
```
