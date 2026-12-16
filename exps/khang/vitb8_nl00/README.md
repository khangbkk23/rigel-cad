# exps/khang/vitb8_nl00/

## Module notes

Original module documentation, moved here so the source files stay short.

### `exps/khang/vitb8_nl00/forensics.py`

```text
VITB8-NL-00 Phase 1 forensics (read-only on existing artifacts; label-free recomputation from existing checkpoints).

  python -m exps.khang.vitb8_nl00.forensics

Writes results/hope_cad/vitb8_nl00/forensics/FORENSICS.json. No training, no selection. Test labels/masks are read
only to describe already-consumed evaluation outcomes.
  A. Q2 effective dose per stage (LOG files): rho*||g_A||/(||g_A||+eps), cos(g_N,g_A), saturation.
  B. Retention decomposition from EVAL_STAGE*.json: signed/positive/peak-based forgetting, backward improvement.
  C. Screw and capsule: decoder AUROC/AP at the checkpoints around acquisition and at the end, normal vs anomalous
     image-score distributions, argmax location of good-image maps, and a raw-feature 1-NN representation ceiling
     (frozen ViT-B/8 layer-9 train features of the category, same 28x28 -> 256 -> Gaussian scorer chain).
```

### `exps/khang/vitb8_nl00/run.py`

```text
VITB8-NL-00 Phase 2: the matched Q2-OFF control (task protocols/task_vitb8_nl_00.md).

Identical to exps.khang.vitb8_q2.train.train except aux=None (rho = 0, no Q2 forward/backward). Everything else is imported
unchanged from the locked VITB8-Q2 sources (features, decoder + init, stage seeds, Replay-24, optimizer, scheduler,
clip, numerics, diagnostics, scorer). Q2-ON's auxiliary pass runs inside fork_rng with dropout disabled and its own
host/negative generators, so the OFF arm consumes the identical data/dropout stream.

  python -m exps.khang.vitb8_nl00.run lock       # comparison contract (sources, VITB8-Q2 lock + results hashes)
  python -m exps.khang.vitb8_nl00.run train      # resumable 15 stages
  python -m exps.khang.vitb8_nl00.run follow     # evaluate each stage as it appears (frozen scorer, per-image scores)
  python -m exps.khang.vitb8_nl00.run summary    # FINAL.json + paired ON vs OFF comparison
```
