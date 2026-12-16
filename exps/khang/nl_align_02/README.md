# exps/khang/nl_align_02/

## Module notes

Original module documentation, moved here so the source files stay short.

### `exps/khang/nl_align_02/m.py`

```text
NL-ALIGN-02-MVTec: fixed-Q2 (G1 FS_B) real-anomaly transfer on existing stage 7-9 checkpoints.

BENCHMARK_DESCRIPTIVE / EXPLORATORY: the MVTec official test is historically exposed. No training here.

Arms: ID = RH-01b R15; FS_B = G1 fixed Q2 mixing; CN = G1 compute-matched normal control; S6 = the shared R15
stage-6 start (all arms share stages 1-6), predicted only for categories 1-6 to measure stage-6 -> s retention.

  g0        G0_AUDIT.json + CUSTODY.json: branch/HEAD, source/checkpoint/encoder hashes vs their locks (G1 seal,
            RH-01b records), MVTec identities with image/mask hashes, P1-DEV identities, state-restoration audit
  prereg    M_PREREG.json: protocol, metrics, the frozen M2 continuation rule (before any new prediction/mask)
  parity    label-free: ID stage-a(c) maps of c in {leather, metal_nut, pill} vs the sealed M1 acq maps
  predict   --seed S: label-free maps (R_D 256^2) + image scores, every arm x stage x acquired category
  seal      PRED_SEAL.json: completeness (expected = actual cells) + hashes
  evaluate  the single mask pass -> M1_METRICS.json
  decide    M2_DECISION.json (applies the frozen rule mechanically)

  CUDA: PYTHONPATH=$PWD python -m exps.khang.nl_align_02.m <cmd>
```

### `exps/khang/nl_align_02/m3.py`

```text
NL-ALIGN-02-MVTec M3: continue the G1 FS_B (fixed Q2) and CN arms through stages 10-15 (owner-authorized after
M2 = Q2_MVTEC_EARLY_INCONCLUSIVE; exploratory, selection-influenced).

Reuses, unchanged, the G1 stage loop (exps.khang.nl_align_01.g1.train_stage / Aux / mix_ / roles) and bank builder
semantics. Writes only under results/hope_cad/nl_align_02_mvtec/m3/ (G1 directories are never touched).

  bank   --seed S  Q2/Q3 bank for categories 10-15 (same hosts rule with stage_max 15; same generators/variants)
  lock             M3_LOCK.json (sources, start checkpoints, bank hashes, owner authorization) before any training
  rerun            runner-equivalence check: FS_B seed 2711 stage 9 from the sealed G1 stage-8 state must be bitwise
                   equal to the sealed G1 stage-9 checkpoint (scratch output, then deleted)
  train  --arm A --seed S   stages 10-15 from the sealed G1 stage-9 state
```

### `exps/khang/nl_align_02/m4.py`

```text
NL-ALIGN-02-MVTec M4: full-stream (stages 10-15) descriptive evaluation of ID (R15), FS_B and CN (M3 runs).

BENCHMARK_DESCRIPTIVE / EXPLORATORY. Same scorer, metrics and bootstrap as exps.khang.nl_align_02.m (M1).

  prereg    M4_PREREG.json: final-verdict rule frozen before any stage-10..15 prediction or mask
  predict   --seed S: label-free maps for every arm x stage 10..15 x acquired category
  seal      M4_PRED_SEAL.json (+ label-free parity of ID stage 15 vs the sealed M1 `fin` maps)
  evaluate  single mask pass -> M4_METRICS.json (stages 10-15; forgetting acquisition -> final with paired CIs)
  decide    FINAL_VERDICT.json
```

### `exps/khang/nl_align_02/posthoc.py`

```text
NL-ALIGN-02-MVTec post-hoc DESCRIPTIVE analyses (written after FINAL_VERDICT; not part of any gate, tunes nothing).

1. Effective auxiliary update mass from the per-step training logs (G1 stages 7-9, M3 stages 10-15):
   r_t = scale_t * ||g_aux|| / ||g_N|| = rho * ||g_aux|| / (||g_aux|| + EPS), i.e. the injected auxiliary norm as a fraction
   of the normal gradient norm (nominal 0.25).
2. Leave-category-out sensitivity of the final stage-15 macro contrasts. The bootstrap is stratified by category x label,
   so category deltas are independent across categories within a replicate; the macro CI is approximated by a normal
   interval from the per-category bootstrap CIs (validated against the full reported CI).
3. Acquisition-vs-retention decomposition: acquisition AP deltas for categories 7-15 and acquisition->final forgetting.
Reads only sealed outputs (LOG*.pt, M4_METRICS.json). Usage: python -m exps.khang.nl_align_02.posthoc
```
