# exps/khang/nl_sgm_01a_c2dom/

## Module notes

Original module documentation, moved here so the source files stay short.

### `exps/khang/nl_sgm_01a_c2dom/evaluate.py`

```text
NL-SGM-01A-C2-DOM sweep — real-anomaly evaluation with the AM03/F2 scorer (opens MVTec test data).

    python -m exps.khang.nl_sgm_01a_c2dom.evaluate check          # scorer reproduces preserved AM03 cells
    python -m exps.khang.nl_sgm_01a_c2dom.evaluate arm ARM        # all 120 (stage, category) cells of one arm

Scorer (unchanged from AM03/F2): exact FP64 1-NN (exps.khang.nl_sgm_01a.exact.nn) of every test patch to the category's
support at that boundary; AM03 native_maps (bilinear 28x28 -> native HxW); image score = map max; native Pixel AP =
exps.khang.cadfinal.metrics.exact_ap over all pixels of the category; Image AUROC = sklearn roc_auc_score. Masks only for
metrics. A cell whose support (gid set) is identical to the previous boundary's is copied (identical rows ->
identical scores), flagged ``reused_from``.
```

### `exps/khang/nl_sgm_01a_c2dom/fps.py`

```text
Farthest-point selection for the C2-DOM sweep: canonical decisions, GPU-accelerated (amendments 01-02).

The canonical rule is ``exps.khang.csg01.select.select_fps`` (CPU, FP64). ``select``:

* small calls (n * k < GPU_MIN_WORK), no CUDA or allow_gpu=False: the canonical function itself;
* large calls: the same algorithm with the FP64 matrix-vector step on the GPU. The first point is computed on the
  CPU with the canonical code (identical mean/argmin). Two FP64 evaluations (any summation order) of
  ``||x||^2 - 2 x.v + v.v`` differ by at most 2 (gamma_768 + 2u)(||x|| + ||v||)^2 <= 8 (gamma_768 + 2u) R^2 and a
  running minimum preserves that bound, so when the largest running min-distance exceeds every other by more than
  BAND = 32 (gamma_768 + u) R^2 the canonical CPU argmax picks the same index (certified step).
* Amendment 02 (ambiguous steps, gap <= BAND; measured ~1 per 2e4-7e4 steps, mostly exact-duplicate rows): the tie set
  (rows within BAND of the top among the top-8) is resolved by recomputing each candidate's running minimum exactly as
  the FPS definition states, min over all selected rows of the direct-difference FP64 squared distance (relative
  error ~1e-13, far below BAND); the largest wins, lowest index on equality (bitwise-identical rows -> lowest index =
  canonical first-occurrence). Here the canonical function's own choice is decided by its rounding; the two can differ
  only at these steps. Every ambiguous step is recorded (count, gap, whether the resolution changed the GPU top-1).
  A tie set filling all 8 slots, or a NaN, falls back to the canonical CPU function.
```

### `exps/khang/nl_sgm_01a_c2dom/stream.py`

```text
NL-SGM-01A-C2-DOM sweep — normal-only stages (no test data is opened here).

    python -m exps.khang.nl_sgm_01a_c2dom.stream fit                 # per-category in-domain codebooks + SEL-pool codes
    python -m exps.khang.nl_sgm_01a_c2dom.stream run ARM [--gpu]     # 15-boundary stream, checkpoints, ledger
    python -m exps.khang.nl_sgm_01a_c2dom.stream normdiag            # SEL-probe capacity diagnostic (B1/B2/B4 final)
    python -m exps.khang.nl_sgm_01a_c2dom.stream b8                  # mechanical B8 decision (create-exclusive)

Stream rule (both codecs) at boundary t, category c = ORDER[t]:
  capacity_t from the ledger (PQ: t+1 codebooks charged) -> candidates = c's SEL-pool rows (PQ: decode(encode(x, CB_c)))
  -> kept[t] = candidates (writer order) -> AD-02 per_group_quota(capacity_t, t+1) -> every category with more rows
  than its quota is FPS-subselected (canonical csg01.select_fps decisions) within its own kept rows (FPSRule._requota).
CB_c is fit only on c's FIT-pool rows (image-disjoint from the SEL pool) when c arrives; never refit.
```
