# exps/khang/nar_acq_01/

## Module notes

Original module documentation, moved here so the source files stay short.

### `exps/khang/nar_acq_01/run.py`

```text
NAR-ACQ-01: normal-only diagnostic of acquisition vs expert aggregation in frozen NAR checkpoints.

    python -B -m exps.khang.nar_acq_01.run lock
    python -B -m exps.khang.nar_acq_01.run execute --owner-authorized

Reads only: frozen BASE, the sealed nested (nar_full_15) and warm (nar_warm_01) stage-15 archives, and the INC
train/good feature caches. Test features, test images, masks, score and metric files are refused by an audit hook.
No parameter is trained; no optimizer exists. Gradients are computed on frozen weights and discarded.

Per arm, per category c (arrival index i), on the first N_EVAL hash-ordered EVAL normals of c:
  own expert i, arrived minimum over experts <= i (acquisition), minimum over all 15 (final), base (zero increment);
  winner frequencies, cross-expert residual matrix, normal tails, global-flattened vs patchwise cosine, patch-norm
  strata, spatial uniformity, output/input norms, collapse checks.
On the first CREDIT normal of c with expert i loaded: full-weight gradients of three losses (global cosine = the
training loss; mean patch 1-cos; mean top-1% patch 1-cos), their alignment, tangent-space share of the rank-8
adapter and gradient norm relative to the base state.
```
