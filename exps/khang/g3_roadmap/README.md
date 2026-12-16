# exps/khang/g3_roadmap/

## Module notes

Original module documentation, moved here so the source files stay short.

### `exps/khang/g3_roadmap/per_prefix_identity.py`

```text
G3-FINAL-ROADMAP Task B: does an ordinary per-prefix (batch, refit-from-scratch) estimator reproduce G3 exactly?

Normal-only: R0 FIT tokens, R1 banks, R2 stage metrics, R0 EVAL normal tokens (train/good). No test data.

    python -B -m exps.khang.g3_roadmap.per_prefix_identity

For stages s in {0, 7, 14}:
  (a) incremental G3 reader: R2 stage_metrics[s]['G3'] (running sum S <- S + sum r r^T, task by task);
  (b) batch per-prefix reader: residuals of ALL tasks <= s recomputed from scratch against the stored banks
      (same assignment rule and chunking as R2: Euclidean NN, members excluded, chunk 8192), stacked, one second
      moment, same shrinkage and inverse square root;
  (c) task-free energies of EVAL normal tokens of 3 categories under (a) and (b) against the union bank.
Writes results/hope_cad/g3_roadmap/PER_PREFIX_IDENTITY.json.
```
