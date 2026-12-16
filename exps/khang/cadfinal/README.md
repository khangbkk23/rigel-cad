# exps/khang/cadfinal/

## Module notes

Original module documentation, moved here so the source files stay short.

### `exps/khang/cadfinal/benchmark.py`

```text
CAD-RESET-FINAL-01 benchmark driver. Irreversible steps last; every output is create-exclusive.

freeze                         FREEZE.json: sources, configurations, manifests, seeds, selection and reporting
                               rules (before any training of this task)
train-memory / score-memory    label-free (exps.khang.cadfinal.memory)
cache-visa / train-visa / score-dino   label-free (exps.khang.cadfinal.dino)
lock                           LOCK.json: FREEZE + every state/checkpoint and score file
evaluate --cohort visa_dev     reads the 240 VisA-DEV masks only; writes SELECTION.json (declared rule)
evaluate --cohort visa_final   requires SELECTION.json; reads the VisA-FINAL masks once
evaluate --cohort mvtec        MVTec official test, BENCHMARK_DESCRIPTIVE (full and without P1-DEV)
timing                         uncontended latency/update probes (no labels)
```

### `exps/khang/cadfinal/dino.py`

```text
Dinomaly-B + Replay-24 (the RH-01b R15 recipe) on the benchmark streams.

MVTec: the existing RH-01b R15 checkpoints (seeds 2711-2713) are scored; nothing is retrained.
VisA : the same recipe on the VisA 12-class stream, unchanged:
  - frozen DINOv2-B reg4 encoder (exps.khang.dinomaly.encoder, 392^2 full field of view), two fused groups;
  - official decoder and loss (exps.khang.dinomaly.official) through exps.khang.rh01.run.train_stage_guarded
    (667 iterations per task, batch 8 current + 8 replay, StableAdamW + WarmCosine rebuilt each task);
  - D4' numerics (FP32 linear-attention core), TF32 off, 2.6 GiB process cap (exps.khang.dinomaly.run.configure);
  - stage seeds (seed*100+1, seed*100+1) at stage 1, else (seed*100+s, seed*100+s+50) (exps.khang.rh01b.run);
  - Replay-24: exps.khang.rh01.common's plan/allocation rule, parameterised by the stream (equality with the MVTec
    rule is a test); stored as encoder features of the buffered training images.
Scores: official R_D chain (exps.khang.dinomaly.readout.dinomaly): 256^2 maps and top-1% image score.
```

### `exps/khang/cadfinal/m1.py`

```text
CAD-RESET-FINAL-01 step M1: full-MVTec-test measurement of the canonical baseline (RH-01b R15, 3 seeds).

No training. BENCHMARK_DESCRIPTIVE / EXPLORATORY (the MVTec official test is historically exposed).

  prereg   M1_PREREG.json: reading rule, metrics, sources (before any mask)
  parity   on-the-fly R_D maps vs the stored RH-01b maps of the 60 P1-DEV images (label-free)
  score    exps.khang.cadfinal.dino.score('mvtec', seed) for the three seeds (label-free)
  lock     M1_LOCK.json: hashes of every score file
  evaluate the single mask pass: per-category native Pixel AP at acquisition and final, macro, pooled
           (histogram), Image AUROC, forgetting; seed-mean with a paired image bootstrap; full test and
           without P1-DEV -> M1_EVAL.json
```

### `exps/khang/cadfinal/memory.py`

```text
Bounded nearest-neighbour support memories on the frozen ViT-B/8 (layer 9) CALM-02 feature caches.

Arms (unchanged implementations, imported):
  CALM_L1       exps.khang.calm01 ``L1_FIXED_U8`` (fixed CALM fast level, eta = 0; shortlist 16, floor 1)
  CADIC_COMPAT  exps.khang.calm01 ``A_CADIC_FP32`` (bitwise-equal to models/cadic_patch_coreset_v1.py; CADIC
                Eq. 1-6 as implemented in this repository; author code unavailable -> project-adapted)
Scorer (identical for both, exps.khang.calm02.score): exact FP64 1-NN Euclidean patch distance; image score CADIC
Eq. (9) with b = 9 (primary for Image AUROC) and max patch (secondary).
The stream follows exps.khang.calm02.run.train exactly (sorted paths, one image per update), restricted to the
benchmark's training identities. States are saved after every task; scoring needs only acquisition (k = j)
and final (k = T - 1) states.
```

### `exps/khang/cadfinal/metrics.py`

```text
One metric implementation for every candidate (readouts differ, metrics do not).

exact_ap      exact non-interpolated pixel AP with tied scores grouped over native-resolution maps; the
              algorithm of ``exps.khang.calm02.native.native_ap`` (uint64 bit-packing, in-place sort), generalised
              from 28x28 patch grids to any native map. Equal to sklearn (tests).
hist          per-image (positive, total) histograms on a fixed range, for the paired image bootstrap and
              for pooled AP across categories (exact pooled AP over ~2-3e9 native pixels does not fit in RAM;
              the binning error is reported against the exact per-category AP).
Readouts      memory arms: frozen P1 readout (28x28 -> native, bilinear, align_corners=False, antialias=False);
              Dinomaly: official map chain (R_D: 392 -> 256, Gaussian) -> native bilinear (exps.khang.dinomaly.readout).
```
