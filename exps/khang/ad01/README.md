# exps/khang/ad01/

## Module notes

Original module documentation, moved here so the source files stay short.

### `exps/khang/ad01/gpu_smoke_worker.py`

```text
Minimal per-GPU smoke worker: touch one small memory, then exit.

Used only by the lightweight two-GPU dispatch test. It builds a small normal
support memory on the visible device, performs exactly one update and one
scoring call, writes a tiny JSON report and exits. It never reads the dataset,
the real feature cache or the development manifest, and it cannot affect any
scientific result.

The point is to prove three things cheaply: the dispatched command line is
accepted, the subprocess starts and exits cleanly, and the process really sees
the GPU it was pinned to.
```

### `exps/khang/ad01/hope_cad_ad01_arms.py`

```text
AD-01 four-arm endpoint evaluation on the permitted development split.

This driver runs the predeclared two-factor design:

    allocation  in {global, spatial}
    scoring     in {global, local}

on the bottle / carpet / hazelnut development data that was already authorised
for the anomaly-signal study. It reads the frozen development manifest rather
than re-deriving a split, so no new test-driven development set is created and
the sealed confirmation manifest is never opened.

Design commitments fixed before any endpoint number was observed:

* Backbone, layer, preprocessing, feature normalisation: the frozen CADIC
  extractor, unchanged.
* Total exemplar budget: 2500 vectors for every arm, at every order seed.
* Spatial partition: one fixed 4x4 grid over the 28x28 patch lattice, used for
  both allocation and scoring locality, so the two factors share one notion of
  position. Partition sensitivity (2x2, 7x7) is reported as a diagnostic only.
* Order seeds: three paired within-task orders in which the category *sequence*
  is permuted but each category's own image order is fixed, matching the
  established paired-order-seed convention.
* No anomaly label enters admission, eviction, scoring or normalisation. Labels
  are read only to compute the reported metrics.
* Primary pixel metric is the benchmark's native-resolution AUPR; the 28x28
  grid AUPR is reported alongside as a declared secondary diagnostic.
```

### `exps/khang/ad01/hope_cad_ad01_cadic_fm.py`

```text
Bounded CADIC forgetting measurement on an isolated evaluation copy.

The archived 15-task run has 16 saved states but never had its forgetting
matrix computed: the benchmark's `fm` phase was never invoked, so the project
has no forgetting number for any method.

A full 15x15 triangular matrix would require 120 state/task evaluations over
1725 test images. On CPU that is roughly 20 hours, which is not a reasonable
use of this task's budget, so this module computes a *bounded* slice instead:

    states  : after bottle (0), after carpet (3), after hazelnut (5), final (14)
    tasks   : bottle, carpet, hazelnut

That is 12 state/task pairs over 310 test images and directly serves the AD-01
question, because the four-arm experiment uses exactly those three tasks. The
slice is reported as bounded; it is not the full continual matrix.

Every archived artifact is treated as read-only. The evaluation copy holds
hard-linked states whose content is byte-identical to the originals, and the
original file identities are verified before and after.
```

### `exps/khang/ad01/hope_cad_ad01_coreset_provenance.py`

```text
Recover CADIC coreset provenance for one task by exact float32 matching.

The archived coreset stores only feature vectors, not source coordinates. Because
CADIC inserts training patch vectors verbatim (no averaging or projection), every
bank vector is bit-identical to some training patch. Re-extracting one task's
`train/good` corpus therefore lets us recover, for each bank vector, the exact
source image and the 28x28 patch position it came from.

This is a diagnostic of what the memory *covers*, not a performance claim. It
performs no memory write and reads no test label.
```

### `exps/khang/ad01/hope_cad_ad01_fast_coreset.py`

```text
Distance-kernel-optimised CADIC coreset for the AD-01 GPU sweep.

Motivation, measured rather than assumed: the frozen CADIC `update()` took
32-40 seconds per image once its bank was full. The bank is only
`2500 x 768` float32, so the arithmetic is trivial; the cost is Python and
kernel-launch overhead. `_closest_pair()` scans an O(M^2) distance matrix in
`pair_chunk_size` tiles by calling `torch.cdist` around a hundred times per
invocation, and `update()` calls it once per replacement, roughly forty times
per image. That is thousands of tiny kernel launches per image.

This module swaps only the distance primitive for the same expansion CADIC
already uses in its Eq. (7) paper-faithful variant:

    d2(x, y) = x2 + y2 - 2 x y^T        (clamped at zero before the sqrt)

The replacement rule, the tie policy, the rejection test, the row order and the
resulting bank semantics are unchanged; only how a distance matrix is formed
changes. Because the change is numerical, not semantic, it is validated against
the frozen reference on the same inputs before the sweep uses it, and the
observed deviation is reported.
```

### `exps/khang/ad01/hope_cad_ad01_normal_support.py`

```text
AD-01 four-arm normal-support memory and anomaly readout.

Two factors are varied independently under a matched total exemplar budget:

    allocation : where bank capacity lives
        GLOBAL  - one unified bank, CADIC Eq.(1)-(6) farthest-point replacement
        SPATIAL - one independent bank per spatial bin, equal capacity per bin

    scoring : which bank entries a query patch may match
        GLOBAL  - the whole bank
        LOCAL   - only the entries allocated to the query patch's spatial bin

That yields the four predeclared arms:

    A = GLOBAL  allocation + GLOBAL scoring   (CADIC reference)
    B = GLOBAL  allocation + LOCAL  scoring
    C = SPATIAL allocation + GLOBAL scoring
    D = SPATIAL allocation + LOCAL  scoring

`B - A` isolates scoring locality with the stored support held fixed.
`C - A` isolates allocation locality with the scorer held fixed.
`D - A` is their joint effect.

Both the allocation binning and the scoring neighborhood are the same fixed
`grid x grid` partition of the 28x28 patch lattice, so the two "spatial" factors
use one consistent notion of location. Coordinates are used only to index the
bank; no task identity is ever available to `fit_task` scoring, and no anomaly
label is read by any fitting, admission, eviction, or normalization step.

The replacement rule, distance kernel, support-density image score, and
pixel-map contract are inherited unchanged from the frozen CADIC reference so
that the comparison isolates the two declared factors.
```

### `exps/khang/ad01/hope_cad_ad01_phase0.py`

```text
AD-01 Phase 0 diagnostics: CADIC reference integrity and `screw` failure mode.

Read-only with respect to every archived artifact. This module loads an existing
frozen CADIC state, re-derives its scores through the unmodified benchmark
protocol, and decomposes the image score into its two published factors so the
failure mode can be attributed rather than guessed.

No training, no memory write, no hyperparameter tuning, and no use of test
labels for any choice. Labels are read only to compute the reported metrics.
```

### `exps/khang/ad01/hope_cad_ad01_profile.py`

```text
AD-01 profiling: locate the real bottleneck before optimizing anything.

Measures, on the actual AD-01 work units:

1. memory update per image (global and spatial allocation)
2. scoring per development image (global and local scoring)
3. host-to-device transfer for a development batch
4. CUDA synchronization overhead, i.e. how much measured time is launch
   asynchrony rather than computation
5. nearest-neighbour search cost in isolation, to judge whether the distance
   kernel is worth touching

No scientific result is produced here. The point is to decide what to optimize
from measurement rather than intuition.
```

### `exps/khang/ad01/hope_cad_ad01_run.py`

```text
Driver for the AD-01 four-arm comparison on the permitted development split.

Runs the predeclared two-factor design (allocation x scoring) over the frozen
bottle/carpet/hazelnut development identities, at three paired category-order
seeds, and reports image AUROC, native-resolution pixel AUPR, the secondary
28x28 pixel AUPR, task-boundary forgetting, support occupancy, update time,
inference latency and persistent bytes.

Nothing here reads the sealed confirmation manifest, an anomaly label inside a
fitting path, or any future task. CPU execution only.
```

### `exps/khang/ad01/hope_cad_ad01_update_profile.py`

```text
Break down `NormalSupportMemory.update()` cost once the bank is full.

The v3 sweep measured 32-40 s per image after the 2500-vector bank saturated,
which makes the approved experiment infeasible. This script attributes that time
to specific operations rather than guessing:

* fill cost (bank not yet full)
* per-update cost once full, split into the nearest-neighbour pass, the
  closest-pair pass and the replacement bookkeeping
* how many candidate iterations the CADIC rule actually performs per image
* how many distinct kernel launches that implies

It also times the matrix-multiply distance variant on the identical inputs, so
the optimisation is judged on measured numbers. Numerical agreement between the
two variants is checked by the companion test, not here.
```

### `exps/khang/ad01/test_hope_cad_ad01_fast_coreset.py`

```text
Numerical equivalence of the optimised CADIC coreset.

The optimised variant changes two things that could in principle alter the
stored bank: how a distance matrix is formed (matrix multiply instead of many
small `torch.cdist` tiles) and how coarsely that matrix is tiled. The CADIC
replacement rule is a farthest-first selection with a lexicographic tie policy,
so a different rounding could in principle select a different pair and diverge.

This module therefore checks equivalence on tiny deterministic inputs against
the frozen reference, at the exact chunking used by the reported sweep. It is
deliberately small: no dataset, no feature cache, no category stream.
```

### `exps/khang/ad01/test_hope_cad_ad01_normal_support.py`

```text
Focused validation for the AD-01 four-arm normal-support memory.

The load-bearing checks are:

1. `arm A` (global allocation, global scoring) reproduces a plain
   `CADICPatchCoresetV1` exactly, so the four-arm comparison is anchored to the
   frozen CADIC reference rather than to a reimplementation.
2. LOCAL scoring restricts the match set to the query patch's own bin without
   changing the stored support.
3. SPATIAL allocation splits capacity exactly, never exceeding the total budget.
4. Both factors are genuinely independent: changing one leaves the other intact.
```

### `exps/khang/ad01/test_hope_cad_ad01_run.py`

```text
Regression tests for the AD-01 execution path.

The two bugs these tests exist for:

1. A retention matrix must be measured on each stage's *actual* boundary state.
   The earlier implementation streamed the whole training set first and only
   then evaluated every boundary, so every matrix row was scored against the
   final state and the forgetting numbers were meaningless. The decisive test
   below makes the score a function of the memory state, so evaluating late
   collapses the rows and evaluating on time keeps them distinct.
2. The dispatcher spawned workers with `--worker` while the parser only accepted
   `--workers`, so every subprocess died on an unrecognised argument. Tests
   assert the flag exists, that dispatch passes it, and that the two workers are
   pinned to different physical GPUs.

All fixtures are synthetic and in memory; no development image or real feature
cache is touched.
```
