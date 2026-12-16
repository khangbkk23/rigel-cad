# exps/khang/rigel_nl01/

## Module notes

Original module documentation, moved here so the source files stay short.

### `exps/khang/rigel_nl01/bench.py`

```text
RIGEL-NL-01 Phase 2 (focused) and Phase 3 (conditional full) downstream evaluation (SPEC.md §5.2-5.4).

    python -B -m exps.khang.rigel_nl01.bench cell <ds> <order> <seed>   # GPU: one cell, writes METRICS_<ds>_<o><s>.json
    python -B -m exps.khang.rigel_nl01.bench focused                    # a|2711 x 3 datasets, then the P2 gate
    python -B -m exps.khang.rigel_nl01.bench full                       # remaining 24 cells (only if P2_GATE passed)
    python -B -m exps.khang.rigel_nl01.bench final                      # P4 promotion gate over 27 cells

Inputs (read-only): cached shipped per-task fits (coreset keys16, S_t, n_t; exps/khang/rigel_cc01/run.py::fit_of), the
full-train token caches (the SC write needs the task tokens), the test token caches, locked RIGEL-CC-01 METRICS
(reference arms Q4T, V1, F4). The candidate arm SC4 is scored at every stage with rigel_cad.metrics exactly as the
references were. a|2711 cells also run the package Q4T at every stage (parity with the locked METRICS) and the
descriptive fp16 arm SC16.
```

### `exps/khang/rigel_nl01/dev.py`

```text
RIGEL-NL-01 Phase 1: normal-only mechanism gate on the registered development split (SPEC.md §5.1).

    python -B -m exps.khang.rigel_nl01.dev audit        # GPU: determinism + save/load/continue (MPDD), bitwise
    python -B -m exps.khang.rigel_nl01.dev run [ds...]  # GPU: FIT -> memory, EVAL -> held-out normal diagnostics
    python -B -m exps.khang.rigel_nl01.dev gate         # CPU: registered P1 gate -> P1_GATE.json

Data: per task, the NL03 registered roles (exps/khang/nl03_multirate_01/spec.py::splits): memory is learned from FIT images
only; EVAL images (normal, never written) are the held-out normals. No test image and no anomaly label is read.
Order a, seed 2711, 8 MiB. Arms: Q4T (package int4_triangular), SC4 (candidate), V1 (package fp16), SC16 (fp16 with
the candidate write; descriptive decomposition only).
```

### `exps/khang/rigel_nl01/forensics.py`

```text
RIGEL-NL-01 forensics (normal-only, no test labels): where does RIGEL-CAD 1.1.1 Q4T@8 lose?

    python -B -m exps.khang.rigel_nl01.forensics memory   # GPU: key survival per task (Q4T@8, fp16@8), cached v1 fits
    python -B -m exps.khang.rigel_nl01.forensics slow     # CPU: per-task residual moments vs the pooled slow statistic
    python -B -m exps.khang.rigel_nl01.forensics classes  # CPU: per-class Q4T - V1 over the 27 locked CC-01 cells

Inputs are read-only: cached per-task fits (keys16, S_t, n_t; RIGEL-ENG-01 checked they equal
RigelCAD.compute_fit), locked CC-01 METRICS, the budget sweep. Nothing here reads anomaly labels except `classes`,
which only re-tabulates already-published locked metrics (no selection is made from it).
```

### `exps/khang/rigel_nl01/sc.py`

```text
RIGEL-NL-01 candidate: state-consistent residual geometry (SC).

One change to RIGEL-CAD 1.1.1, in the slow level's write only (SPEC.md §3):

    shipped   S_t = S_{t-1} + sum_{x in X_t \ C_t} (x - nn_{C_t}(x)) (x - nn_{C_t}(x))^T,   n_t = n_{t-1} + |X_t \ C_t|
    SC        S_t = S_{t-1} + sum_{x in X_t}       (x - nn_{M_t}(x)) (x - nn_{M_t}(x))^T,   n_t = n_{t-1} + |X_t|

C_t: the task's 1 % greedy k-centre coreset (fp16). M_t: the fast level's keys *as stored and scored* right after the
task's write (consolidated to capacity; dequantised int4 for 'int4_triangular'). nn: Euclidean nearest key, as in
rigel_cad.ops.residual_moment. Everything else (coreset, consolidation, shrinkage 0.5, W, energy, read-out, storage,
byte accounting) is the shipped package code, unchanged. In NL terms the slow level's context flow becomes the
gradient of the fast level's objective 0.5 min_m ||x - m||^2 evaluated at the fast level's actual state M_t (instead
of at the virtual per-task state C_t).
```
