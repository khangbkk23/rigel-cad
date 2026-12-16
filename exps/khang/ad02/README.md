# exps/khang/ad02/

## Module notes

Original module documentation, moved here so the source files stay short.

### `exps/khang/ad02/hope_cad_ad02_analysis.py`

```text
AD-02 mechanism analysis.

Reads the stored per-run records and answers the three competing explanations
with paired, per-seed contrasts rather than significance claims:

    H1 spatial locality       S4 - R4 : identical groups, sizes, quotas and
                              per-image patch populations; only spatial
                              adjacency differs
    H2 reduced competition    the fineness family G(1) < S2(4) < S4(16) < S7(49)
                              groups, and the fact that R4 has S4's group size
    H3 old-support mediation  treatment -> mediator (retained early-task slots and
                              origin-conditional coverage) -> outcome, with the
                              correlational and the manipulated parts separated

It also aggregates the mandated secondary measurements: false-positive
distributions, update cost split by fill and steady state, inference latency,
persistent bytes and transient working memory.

Writes `results/hope_cad/ad02/analysis.json` and prints the tables used in the
scientific report.
```

### `exps/khang/ad02/hope_cad_ad02_memory.py`

```text
AD-02 instrumented normal-support memory.

The memory is AD-01's `NormalSupportMemory` with three deliberate changes, none
of which touches the scoring path or the replacement rule:

1. **Exact provenance.** Every group bank is a
   `TrackedFastCADICPatchCoresetV1`, so the originating task, image and patch
   position of every surviving row are recorded where the replacement decision is
   made. This replaces AD-01's one-dimensional bin-id coreset, which applied the
   CADIC rule in the wrong space and could not record task origin at all.
2. **Arbitrary partitions.** `assignment` supplies the group id of every one of
   the 784 lattice positions, so the spatial grids and the balanced non-spatial
   random control run through exactly the same code path. Group count and group
   quotas are still derived from the AD-01 rule.
3. **Correct occupancy accounting.** The global arm reports one bank, and every
   per-group view is explicitly disjoint. AD-01's diagnostic listed 16 pointers
   to the *same* bank for a global allocation, so `sum(bin count)` was 16x the
   true size.

Scoring is **global** in every AD-02 arm: a query patch may match any stored
exemplar, whatever group it lives in. Only where capacity is spent differs
between arms.
```

### `exps/khang/ad02/hope_cad_ad02_partition.py`

```text
AD-02 partition generators: spatial grids and the balanced random control.

AD-01 varied allocation with a single geometry, the `4x4` grid over the 28x28
patch lattice, so it could not tell *spatial locality* apart from *reduced
per-group competition*. AD-02 adds a control that holds every competition-
relevant quantity fixed and destroys only the spatial structure:

    spatial `g x g`     each group is one contiguous block of the lattice
    random R4           each group holds the same number of positions, but no
                        two positions in a group are lattice neighbours

The random draw is validated and ranked using **position geometry only**. It
never sees a feature, a label, a score or a metric, so the selection cannot tune
the control toward or away from the endpoint.

Why the control is not "renamed bins": the group count, every group's size, every
group's exemplar quota and the number of patches each group receives per image
are identical to the spatial `4x4` arm. The only quantity that differs is whether
the positions that share a group are neighbours on the lattice, which is exactly
the variable H1 claims is responsible for the AD-01 gain.
```

### `exps/khang/ad02/hope_cad_ad02_run.py`

```text
AD-02 runner: capacity-allocation mechanism validation.

Runs five allocation arms at a matched 2500-vector budget with **global scoring**
everywhere, and records, at every task boundary, the provenance of every stored
exemplar, the replacement events of that stage, per-group occupancy, old-task
normal-support coverage, false-positive distributions, update cost, inference
latency, persistent bytes and transient working memory.

Arms:

    G   global allocation                 (matched CADIC-compatible reference)
    S2  spatial 2x2                       (coarse fineness)
    S4  spatial 4x4                       (AD-01 arm C; replay check)
    S7  spatial 7x7                       (fine fineness)
    R4  balanced non-spatial random x3    (same groups/capacities as S4)

The G and S4 arms must reproduce the archived AD-01 arm A and arm C records
exactly; a mismatch is an integrity blocker. Everything is checkpointed per run
and the runner resumes from existing checkpoints.

Local scoring is deliberately absent: AD-01 showed it is dominated on accuracy,
inference latency and forgetting, and AD-02 does not re-test it.
```

### `exps/khang/ad02/hope_cad_ad02_tracked_coreset.py`

```text
AD-02 provenance-tracking CADIC coreset.

AD-01 could not answer its own mediation question because the archived records
never stored *which task* each surviving exemplar came from. Its global
allocation tried to recover that by running a second, one-dimensional coreset
over the bin ids, which applies the CADIC replacement rule in *bin-id* space
rather than in feature space; the two banks therefore need not agree row for row.

This module records provenance where the decision is actually made. The update
loop is the AD-01 `FastCADICPatchCoresetV1` loop, reproduced line for line, with
metadata written alongside every row that is inserted or replaced:

    origin_task[row]      originating task id
    origin_image[row]     originating image index inside that task
    origin_position[row]  row-major patch position in the 28x28 lattice
    insert_step[row]      global image counter at insertion time

The metadata is written only on rows the rule selected, so it cannot influence
the rule. Metadata is held in Python containers rather than device tensors: the
replacement loop fires hundreds of times per image and a device scalar read per
event would synchronise the GPU that many times. Equivalence with the untracked
AD-01 coreset is asserted bitwise by `test_hope_cad_ad02_tracked_coreset.py`
and, on the real stream, by the exact replay of the archived AD-01 records.
```
