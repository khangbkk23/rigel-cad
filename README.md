# RIGEL-CAD

RIGEL-CAD is a continual anomaly detector for a stream of industrial categories. It learns from normal images only,
keeps a fixed persistent-memory budget (8 MiB by default) and needs no task identity at test time.

A frozen DINOv2 ViT-B/14 (reg4) encoder feeds two memories with different update frequencies:

- **Exemplar memory (fast):** a key bank, consolidated by greedy k-centre at every task boundary.
- **Residual geometry memory (slow):** the second moment of the key residuals, accumulated over the whole stream. It
  defines the whitening metric used for scoring.

Nothing is trained by gradient descent. Method details, all results and provenance are in
[`rigel_cad/README.md`](rigel_cad/README.md).

## Main results

Order a, seed 2711, 8 MiB persistent state, task-agnostic final model.

| Dataset | Storage | Pixel AP | Image AUROC | Forgetting |
|---|---|---|---|---|
| MVTec AD (15 tasks) | fp16 | 0.5927 | 0.9826 | 0.0333 |
| | int4_triangular | 0.6304 | 0.9926 | 0.0074 |
| VisA (12 tasks) | fp16 | 0.4603 | 0.9349 | 0.0119 |
| | int4_triangular | 0.4749 | 0.9707 | 0.0053 |
| MPDD (6 tasks) | fp16 | 0.5082 | 0.9399 | 0.0128 |
| | int4_triangular | 0.5170 | 0.9598 | 0.0012 |

Robustness over 3 orders × 3 seeds, MVTec AD 2, the budget curve and runtime are in
[`rigel_cad/README.md`](rigel_cad/README.md#results); every number is backed by a file in [`results/`](results/).

## Repository layout

| Path | Content |
|---|---|
| `rigel_cad/` | The RIGEL-CAD package (installable, tested) |
| `scripts/` | Run scripts of the thesis, results summary, baseline runners |
| `exps/` | Research experiments, one folder per author: `exps/khang/` ([index](exps/khang/INDEX.md)), `exps/tai/` ([README](exps/tai/README.md)) |
| `models/`, `training/`, `dataset/`, `conf/`, `utils/` | Baselines (CADIC, ReplayCAD, Meta-NATH, HOPE-CAD), data loaders, configs, shared utilities |
| `results/` | Curated results with an index ([`results/README.md`](results/README.md)) |
| `docs/` | Reports, thesis figures, literature benchmark tables ([`docs/README.md`](docs/README.md)) |

## Installation

```bash
python3.11 -m venv .venv && . .venv/bin/activate
pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu126   # or .../whl/cpu
pip install -e .                                     # rigel_cad + runtime dependencies
pip install -r requirements-exps.txt                 # research code in exps/ (optional)
pip install -r requirements-dev.txt                  # pytest, ruff
```

**Encoder weights.** They are loaded from local files and checked by sha256:

| Backbone | File | Source |
|---|---|---|
| DINOv2 ViT-B/14 reg4 (default) | `checkpoints/dinov2/dinov2_vitb14_reg4_pretrain.pth` | official DINOv2 release (`dinov2_vitb14_reg4_pretrain.pth`) |
| ViT-B/8 IN-21k (ablation) | `checkpoints/cadic/vit_base_patch8_224_augreg_in21k_state_dict.pth` | timm `vit_base_patch8_224.augreg_in21k`, saved as a state dict |

**Datasets.** MVTec AD, VisA, MPDD and MVTec AD 2 are not redistributed. Expected layouts are described in
[`rigel_cad/README.md`](rigel_cad/README.md#implementation-notes) (`data.py`).

## Usage

```bash
cp scripts/env.example.sh scripts/env.sh        # set the dataset paths
bash scripts/smoke.sh                           # unit tests + one MPDD stream
bash scripts/run_paper.sh                       # main results (3 datasets x 3 orders x 3 seeds, fp16 and int4)
bash scripts/run_ad2.sh                         # MVTec AD 2
bash scripts/make_tables.sh                     # paper tables + results summary
```

Every script accepts `--dry-run` and resumes where it stopped; see [`scripts/README.md`](scripts/README.md).
Single runs go through the CLI, for example:

```bash
rigel-cad stream --dataset mvtec --data-root data/mvtec --order a --seed 2711 --budget-mib 8
rigel-cad stream --dataset visa --data-root data/visa --storage int4_triangular
```

## Tests

```bash
pytest                                          # rigel_cad unit tests (CPU)
RIGEL_RESEARCH_CACHE=/path/to/cache pytest rigel_cad/tests/test_equivalence.py   # bitwise check vs research code (CUDA)
```

## License

MIT, see [`LICENSE`](LICENSE).
