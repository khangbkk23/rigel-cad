# exps/khang/vitb8_q2/

## Module notes

Original module documentation, moved here so the source files stay short.

### `exps/khang/vitb8_q2/train.py`

```text
VITB8-Q2 training: ViT-B/8 single-stream Dinomaly + Replay-24 + Fixed Q2 from stage 1, seed 2711, 15 stages.

  python -m exps.khang.vitb8_q2.train smoke    # real-feature smoke (few steps, stages 1 and 2 setups); writes SMOKE.json
  python -m exps.khang.vitb8_q2.train lock     # freeze sources / config / seed / metric contract (before any evaluation)
  python -m exps.khang.vitb8_q2.train train    # full stream; resumes from the latest completed stage boundary

Reused unchanged: Replay-24 allocation (exps.khang.rh01.common.buffer_index), R15 stage seeds (exps.khang.rh01b.run.stage_seeds),
Batches / MICRO / configure (exps.khang.dinomaly.run), StableAdamW per-block groups (exps.khang.nlcad.fast.block_optimizer),
WarmCosine + clip 0.1 (exps.khang.dinomaly.official), hard-mining cosine loss, FP32 linear-attention core (exps.khang.rh01.numerics),
FS_B constants / host roles / norm-matched mixing (exps.khang.nl_align_01.g1), ranking loss (exps.khang.nlcad.objectives),
host sets and stage-lawful access (exps.khang.nlcad.bank). The stage loop is exps.khang.nl_align_01.g1.train_stage with the
two-group forward replaced by the single-stream forward and an optional replay (stage 1 has none).
```
