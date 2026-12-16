# exps/khang/rigel_gg01/

## Module notes

Original module documentation, moved here so the source files stay short.

### `exps/khang/rigel_gg01/explore.py`

```text
GG-01 exploratory diagnostic (owner request 2026-11-26, after the registered DEV stream): where is GG-01 weak on
MVTec AD and VisA? NOT part of the registered gate (PREREG.md); it cannot change the DEV verdict.

Order a, seed 2711, arms V1 and GG01; final stage only; scored on the existing development cohorts:
  VisA-DEV  240 images (exps.khang.cadfinal.common.visa_split, 10 normal + 10 anomalous per class; a subset of the official
            VisA test set, which is why it was not used as the gating DEV set)
  MVTec P1  the 60 consumed P1/CALM-00A development images (exps.khang.calm02.data.p1_development_paths)
Training-side diagnostics (test-free): keys retained per task and mean normal-token energy of a held-aside training
sample per task, under each arm's final state.

    python -B -m exps.khang.rigel_gg01.explore
```

### `exps/khang/rigel_gg01/full.py`

```text
GG-01 FULL validation (registered in exps/khang/rigel_gg01/PREREG.md §7). Runs only after DEV_VERDICT = GG01_DEV_PASS.

27 cells (MVTec AD / VisA / MPDD x orders a, b, c x seeds 2711-2713). In every cell the GG01 arm is scored at every
stage (forgetting) and the V1 arm at the final stage, which must equal the locked E@8 final-stage grids bitwise.
v1 metrics are the locked ones (exps.khang.g3e_paper_01.tables.row, read-only); GG01 metrics use the same locked evaluator
(exps.khang.nl03_pressure_00.evaluate.run_task) with the same arguments as exps.khang.g3e_paper_01.run.metrics.

    python -B -m exps.khang.rigel_gg01.full run       # all cells (GPU) + metrics (CPU), resumable
    python -B -m exps.khang.rigel_gg01.full gate      # registered FULL gate -> FULL_VERDICT.json
```

### `exps/khang/rigel_gg01/gg.py`

```text
GG-01 method code: geometry-guided exemplar consolidation, and the controlled arms of the GG-01 study.

Only the metric of the task-boundary *global consolidation* changes between v1 and GG-01:

    v1     K_t = KCenter_P(K_{t-1} u C_t, m)        P = seeded Gaussian projection 768 -> 128 (rigel_cad.ops)
    GG-01  K_t = KCenter_{W_{t-1}}(K_{t-1} u C_t, m)   d^2(x, y) = ||(x - y) W_{t-1}||^2, full 768-d, exact
           (task 1, or whenever no slow statistic exists yet: the v1 rule)

C_t (1 % per-task coreset), S_t (residual moment against C_t), the shrinkage, the key capacity, the encoder, the
scoring and the read-out are the v1 objects, computed by the v1 primitives (rigel_cad.ops), unchanged.

Arms (one shared per-task fit: C_t, S_t, n_t):
    V1    frozen RIGEL-CAD: v1 consolidation, cap (B - S_B)/1536, whitened scoring with W_t
    GG01  GG-01 consolidation, same cap, same scoring
    F     fast-only control: v1 consolidation, cap B/1536, Euclidean scoring
    U     unbounded reference: union of all C_t, whitened scoring
    CCW   ContCore-style control: base-set-aware greedy expansion of the task tokens against K_{t-1} (projected
          metric P, n_t = |C_t|), then v1 consolidation; cap and scoring of V1 (isolates the selection rule)
    CCE   ContCore-style, Euclidean scoring, cap B/1536 (isolates the selection rule without whitening; compare F)
```
