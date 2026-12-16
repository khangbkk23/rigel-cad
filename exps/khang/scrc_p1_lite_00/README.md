# exps/khang/scrc_p1_lite_00/

## Module notes

Original module documentation, moved here so the source files stay short.

### `exps/khang/scrc_p1_lite_00/custody.py`

```text
SCRC-P1-LITE-00 data custody (prereg §13): phase-gated ``open`` audit hook, access log, guarded feature files.

Phases
  PRE  preparation / tests: train-side data only; no test feature, manifest, mask, label, VisA, historical eval output.
  S    Phase S: additionally the 15 MVTec ``*_test.pt`` feature files (``features`` key only, via ``guarded_features``);
       MVTec train features are no longer needed and are refused.
  L    Phase L: additionally the AM03 ``DATASET_MANIFEST.json`` and ``data/mvtec/<c>/ground_truth/**`` masks, and the
       ``rows`` key of the test feature files (order check).
Always refused: any path containing ``visa`` (case-insensitive), ``FINAL``, MVTec RGB test images (``/test/``),
historical evaluation outputs. Scope: absolute paths under the repository or ``/mnt``; code files are exempt (as P0).
The hook cannot be removed once installed, so ``install`` is idempotent and the phase is a module variable.
```

### `exps/khang/scrc_p1_lite_00/evaluate.py`

```text
SCRC-P1-LITE-00 Phase L — metrics, fold selection, screening statistics and outcome (prereg §7-§10).

    python -m exps.khang.scrc_p1_lite_00.evaluate --owner-authorized-A5      # real run (owner checklist A5 required)

CPU only (CUDA is hidden before any CUDA call and asserted uninitialised at the end). Refuses to run unless
ENGINEERING_LOCK.json and SCORES_LOCK.json verify (every score-file hash) and no RESULT.json exists. Custody phase L:
the AM03 DATASET_MANIFEST.json and data/mvtec/<c>/ground_truth/** masks are opened only here, after SCORES_LOCK.

Metric definitions are the C2-DOM evaluator's: am03_eval.native_maps (FP32 cast, bilinear 28x28 -> native,
align_corners=False, antialias=False), image score = map max, native Pixel AP = cadfinal.metrics.exact_ap over all
pixels of the category, Image AUROC = sklearn roc_auc_score. Pooled native Pixel AP (descriptive) uses the project's
65,536-bin histogram rule (cadfinal.metrics.hist / ap_from_hist; exact pooled AP does not fit in RAM), with the
per-category binning error reported.
```

### `exps/khang/scrc_p1_lite_00/hybrid.py`

```text
Hybrid certified exact 1-NN (prereg §6.1): device FP32 screen, CPU FP64 batch-invariant final.

The screen is ``exps.khang.nl_cad_pilot_00.nnx.certified_nn`` line for line (same q_chunk / r_chunk loops, same addmm, same
per-query band including the metric term ``nnx._extra``), with every band input (z rows, ||r||^2 rounded to FP32,
R, R_x, z_q, ||z_q||, ||x_q||) computed on the CPU exactly as the CPU path computes it and then moved to the device;
only the GEMM, the running minimum and the band comparison run on the device. The candidate pairs are re-evaluated
on the CPU with ``nnx._ref`` (``exact.reference``-equivalent for metric None; ``scrc.metric_dist_pairs`` otherwise)
and reduced lexicographically over (distance, id). Because the CPU reference is batch-invariant and every candidate
set is a certified superset of the minimisers, the result is bitwise the CPU ``nnx.certified_nn`` result whatever
the device screen rounding (test U4). Leave-image-out is not supported (test queries are not bank members).
```

### `exps/khang/scrc_p1_lite_00/score.py`

```text
SCRC-P1-LITE-00 Phase S — label-free scoring of the 14 arms (prereg §6, §11, §12).

    python -m exps.khang.scrc_p1_lite_00.score --owner-authorized-A4      # real run (owner checklist A4 required)

Real mode refuses to start unless ENGINEERING_LOCK.json verifies, the lock/prereg/plan/inputs/old locks verify, the
C2-DOM lock verifies, CUDA is available, and no previous Phase S output exists. Custody phase S: the 15 MVTec
``*_test.pt`` files are opened through ``custody.guarded_features`` (``features`` key only); manifests, masks, labels,
VisA and historical evaluation outputs are refused by the audit hook. Phase L is never started from here (A6 = no).

``run(..., mode="smoke")`` is the engineering smoke (test U10): identical code path on CPU with MVTec *train* eval-probe
images (normal, not bank members) as queries, custody phase PRE, outputs in a scratch directory.
```
