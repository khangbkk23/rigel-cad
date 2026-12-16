# exps/khang/csg00/

## Module notes

Original module documentation, moved here so the source files stay short.

### `exps/khang/csg00/fit_modes.py`

```text
Deterministic two-mode bounded-support fitting (Arm B).

Registered fitting rule (G0):

* per spatial bin, all descriptors of the causal writer prefix (event order, then
  row-major position order);
* K=2 mode clustering by deterministic k-means++ initialisation (4 restarts) and
  full-batch Lloyd iterations, selecting the restart with the lowest inertia
  (ties -> lowest restart index); the "mini-batch" limit with batch = all bin
  descriptors is used because G2 is an OFFLINE STATIC feasibility study;
* per cluster: population covariance (1/n), top q=4 eigenvectors, eigenvalues
  ``lambda_j``; R_j = 2 sqrt(lambda_j + eps), rho = sqrt(trace - sum lambda);
* modes with fewer than N_MIN_MODE assigned descriptors are dropped; a bin with
  no ready mode is a pre-registered BLOCKED condition.

No anomaly value or outcome participates in fitting.
```

### `exps/khang/csg00/g3_design.py`

```text
G3 DESIGN ONLY — default-deny fresh real-anomaly evaluation contract.

This module is **not executed** on any real anomaly cohort in CSG-00.  It is
implemented and unit-tested only with synthetic fixtures.  The default CLI
refuses to run without an independently authorised fresh-cohort manifest, and
refuses any path under historically exposed anomaly roots.

Required future authorisation (separate task): a fresh, legally usable anomaly
cohort with at least one object and one texture category, a locked one-shot
protocol, and a prediction-before-mask seal.  MVTec official-test data, VisA,
the consumed P1/NPIM DEV cohort and the sealed confirmation identities are
forbidden by construction.
```

### `exps/khang/csg00/run.py`

```text
CSG-00 G2 execution: bounded normal-only geometry feasibility.

Usage (after G0 lock and G1 tests):

    python -m exps.khang.csg00.run verify
    python -m exps.khang.csg00.run lock
    python -m exps.khang.csg00.run parity --device cuda
    python -m exps.khang.csg00.run experiment --device cpu --tag cpu
    python -m exps.khang.csg00.run experiment --device cuda --tag cuda
    python -m exps.khang.csg00.run seal

No anomaly, test, mask, consumed-DEV or sealed identity is opened.  The only
data reads are the frozen normal feature cache and normal train/good identities.
```

### `exps/khang/csg00/scoring.py`

```text
Exact distance functions for CSG-00 arms A, B and C.

Arm A and C use an exact Euclidean nearest-neighbour distance inside the query
patch's spatial bin.  Arm B uses the closed-form distance to the bounded support
``{mu + U a + v : |a_j| <= R_j, U^T v = 0, ||v|| <= rho}``:

    dist(z, S) = sqrt( sum_j max(|a_j| - R_j, 0)^2 + max(||e|| - rho, 0)^2 )

with ``a = U^T (z - mu)`` and ``e = (z - mu) - U a``.

CPU canonical scores are computed in float64.  The CUDA path computes candidate
neighbours in float32 and recomputes the selected candidates in float64, which
keeps scores numerically accurate while bounding FP32 cost.  A CPU/CUDA parity
check is part of the run evidence.
```
