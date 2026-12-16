# scripts/

Run scripts of the thesis. Run them from anywhere; they `cd` to the repository root.

## Setup

```bash
cp scripts/env.example.sh scripts/env.sh   # then edit the dataset paths (env.sh is git-ignored)
```

## Scripts

| Script | What it runs | Output |
|---|---|---|
| `smoke.sh` | CPU unit tests + one MPDD stream (no bootstrap) | `results/rigel_cad/smoke/` |
| `run_stream.sh DATASET [ORDER] [SEED] [BUDGET_MIB] [STORAGE] [args]` | One continual stream | `results/rigel_cad/streams/` |
| `run_paper.sh [DATASET ...]` | Main results: 3 datasets × 3 orders × 3 seeds at 8 MiB, fp16 and int4 | `results/rigel_cad/streams/` |
| `run_ablations.sh [DATASET ...]` | Unbounded (U), fast level only (F), FIFO, ViT-B/8 | `results/rigel_cad/streams/` |
| `run_budget_sweep.sh [DATASET ...]` | Budget curve 2–24 MiB, both storage formats | `results/rigel_cad/budget_sweep/` |
| `run_ad2.sh [STORAGE]` | MVTec AD 2 stream, per-stage AU-PRO, submission maps | `results/rigel_cad/ad2/` |
| `run_bench.sh [STORAGE] [DATASET ...]` | Speed and memory from raw images | `results/rigel_cad/bench/` |
| `make_tables.sh` | Paper tables + results summary | `results/rigel_cad/paper/` |
| `make_figures.sh [FIGURE]` | Thesis figures (chapters 5–6) | `results/rigel_cad/figures/` |

Every script:
- accepts `--dry-run` to print the commands without running them;
- skips a cell whose result file already exists, so an interrupted run resumes;
- appends a log (time, host, commit, command) under `<output>/logs/`.

Typical order: `smoke.sh` → `run_paper.sh` / `run_ad2.sh` / `run_bench.sh` → `make_tables.sh` → `make_figures.sh`.

## Other folders

| Folder | Content |
|---|---|
| `benchmarks/` | CADIC and ReplayCAD baseline runners |
| `exps/` | Runner shims of the research experiments in `exps/khang/` |
| `hope_cad/` | Frozen-feature extraction and probes used by the HOPE-CAD experiments |
| `legacy/` | Meta-NATH / HOPE-CAD pipeline scripts from the early project phase |
| `download_transfer_data.sh` | Download and prepare MVTec AD from the pinned mirror |
