# exps/khang/nl_drift_00/

## Module notes

Original module documentation, moved here so the source files stay short.

### `exps/khang/nl_drift_00/stats.py`

```text
NL-DRIFT-00 GPU phase: per-image residual sufficient statistics under every relevant decoder checkpoint.

    python -m exps.khang.nl_drift_00.stats

For each category c (stream order) and each boundary t >= a(c), with theta_t = checkpoint of stage t+1:
  raw grids of the trained-once pool T_c, the unseen pool U_c (bottle/carpet/hazelnut) and c's ever-replayed images;
  PQ-decoded grids (c's C2-DOM codebook) of every witness candidate (union over draws of W(4), cohorts T and U).
Per image: n=784, S1 = sum r, S2 = sum r^2 with r = max(0, 1-cos), and S1raw = sum (1-cos) (for PV3), FP64.
Also the FP64 centroid of each category over all R15 train patches. Writes STATS.pt and STATS_LOCK.json
(create-exclusive). Label-free; refuses to run without LOCK.json; custody hook installed before any data access.
```
