# exps/khang/nanm_repro_01/

## Module notes

Original module documentation, moved here so the source files stay short.

### `exps/khang/nanm_repro_01/run.py`

```text
NANM-REPRO-01: reproduce BENCH-G3 / NANM-G3 with the UNCHANGED oracle (protocols/task_nanm_repro_01.md).

The oracle (exps/khang/bench_g3/run.py, exps/khang/bench_g3/metrics_split.py, exps/khang/vbench_00/run.py) is imported and called
as-is. Only module-level path constants are rebound to run-owned locations (`bind`):
    bench_g3:  OUT -> results/hope_cad/nanm_repro_01/bench_g3 (E:, small JSON)
               CACHE/FEAT/NORM/SCORE -> $NANM_REPRO_CACHE/bench_g3 (K:, token caches, states, scores)
    vbench_00: OUT -> results/hope_cad/nanm_repro_01/vbench_00, FEAT -> $NANM_REPRO_CACHE/vbench_00/features
The historical directories results/hope_cad/{bench_g3,vbench_00} are read-only references (Tier-H).
Each phase runs in its own process with the same torch flags as the oracle's CLI.

    python -B -m exps.khang.nanm_repro_01.run <phase>
phases: gate1 custody extract_mpdd gate2 extract_visa vlock normal_mpdd normal_visa relock extract_test score gate4
        metrics_mpdd metrics_visa compare
```
