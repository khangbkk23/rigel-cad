# exps — research experiments

The final method lives in `rigel_cad/`. This folder holds the research code behind it, one sub-folder per author.

| Folder | Content |
|---|---|
| [`khang/`](khang/) | HOPE-CAD, NANM / G3 and RIGEL-CAD development experiments ([index](khang/INDEX.md)) |
| [`tai/`](tai/) | Nested replay CAD (Tài): learned replay for continual anomaly detection, separate project with its own Pixi environment ([README](tai/README.md)) |

`khang/` runs from the repository root, e.g. `python -m exps.khang.<folder>.<module>`. `tai/` runs from its own folder (`cd exps/tai && pixi run ...`).
