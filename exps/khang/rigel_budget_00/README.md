# exps/khang/rigel_budget_00/

## Module notes

Original module documentation, moved here so the source files stay short.

### `exps/khang/rigel_budget_00/sweep.py`

```text
RIGEL-BUDGET-00: budget ablation of the frozen RIGEL-CAD 1.1 storage formats, 2 to 24 MiB (descriptive).

    python -B -m exps.khang.rigel_budget_00.sweep <ds>      # GPU: mvtec | visa | mpdd (order a, seed 2711)
    python -B -m exps.khang.rigel_budget_00.sweep summary

No new method and no selection: the two shipped storage formats are run unchanged at a fixed grid of budgets
registered here before any result of this sweep was seen:
    fp16 (v1)          4, 6, 8, 12, 16, 24 MiB       (fp16 needs >= 2.25 MiB for the slow statistic alone)
    int4_triangular    2, 3, 4, 6, 8, 12, 16, 24 MiB
The official test sets were evaluated in earlier work, so this is a descriptive curve on exposed benchmarks, not a
held-out validation, and nothing is chosen from it.

Per dataset (canonical K: token caches and cached v1 per-task fits, read-only):
  * the budget-independent per-task fit (coreset keys, S_t, n_t) is the cached v1 fit; RIGEL-ENG-01 checked that it
    equals the package's RigelCAD.compute_fit on every task. Each budget's model receives the same fits through
    RigelCAD.write_task, i.e. the same computation as fit_task;
  * every stage of every model is fingerprinted (sha256 of the stored keys / codes and of W). Budgets whose
    capacity never binds have identical fingerprints at every stage and are scored once (reported as identical_to);
  * every category is scored at every stage from its acquisition on (forgetting), metrics with rigel_cad.metrics
    (no bootstrap);
  * anchors: fp16 @ 4 / 8 / 16 MiB must equal the locked per-stage metrics (G3E-PAPER-01 A3 / NL03-MULTIRATE-01 E),
    int4 @ 8 MiB the locked RIGEL-CC-01 Q4T metrics.
```
