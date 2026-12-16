# results/

Curated results of the thesis: summaries, metrics, tables, run ledgers and pre-registered protocols. Heavy artefacts
(per-image predictions, anomaly maps, grids, model states, logs, figures) are not in Git.

| Path | Content |
|---|---|
| `rigel_cad/` | RIGEL-CAD, the final method: streams, MVTec AD 2, speed benchmark, budget sweep, paper tables |
| `hope_cad/<experiment>/` | Research experiments; `<experiment>` is the folder of the code in `exps/khang/` |
| `INDEX.jsonl` | One line per file: what it is and which code produced it |
| `SUMMARY.md` | Per-experiment overview with headline numbers, generated from `INDEX.jsonl` |

## INDEX.jsonl

Each line is a JSON object:

| Field | Meaning |
|---|---|
| `path` | File path from the repository root |
| `group` | `rigel_cad` or `hope_cad` |
| `experiment` | Experiment folder (`exps/khang/<experiment>/` for `hope_cad`) |
| `kind` | `results`, `metrics`, `summary`, `table`, `ledger`, `protocol`, `verification`, `notes` or `data` |
| `description` | What the file contains (dataset, order, seed when the name says so) |
| `code` | Code that produced the file |
| `bytes`, `sha256` | Size and checksum of the file |

```bash
python scripts/summarize_results.py index     # rebuild INDEX.jsonl after adding or changing results
python scripts/summarize_results.py           # verify checksums and write SUMMARY.md
python scripts/summarize_results.py --check   # verify only (exit 1 on mismatch)
```

Descriptions can be edited by hand in `INDEX.jsonl`; `index` keeps them when it rebuilds the file.

## Path placeholders

Machine-specific paths recorded inside the files are written as `$RIGEL_CACHE` (token and research caches),
`$MVTEC_AD2_ROOT`, `$MVTEC_EVAL_CODE` and `$MVTEC_AD2_UTILS` (see `scripts/env.example.sh` and `utils/paths.py`).
Pre-registered protocol documents referenced as `protocols/...` are not part of the repository.
