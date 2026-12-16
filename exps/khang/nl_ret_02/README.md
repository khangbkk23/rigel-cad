# exps/khang/nl_ret_02/

## Module notes

Original module documentation, moved here so the source files stay short.

### `exps/khang/nl_ret_02/common.py`

```text
NL-RET-02 shared definitions: boundary rows, causal probe identities (exact R15/FS_B sampler replay), lineage.

Boundary s -> s+1 (s = 1..14). Observation point: theta_s (verified end-of-stage-s checkpoint), M_s = Replay-24 members
held at the end of s (= the buffer replayed during s+1), and the incoming task t = s+1's normal training set, which is
loaded in full (`current = load_features(c)`) BEFORE the first optimizer step of stage t in both R15
(exps/khang/rh01b/run.py::train) and FS_B (exps/khang/nl_align_01/g1.py::train, exps/khang/nl_align_02/m3.py). Row (c, s): old category c
with a(c) <= s, outcome over s -> s+1 (the NL-RET-01A rows and targets, unchanged).

Probe identities: the incoming-task halves of the first K training minibatches of stage t, regenerated with the very
same code path (DR.Batches and the stage generator `RB.stage_seeds('R15', seed, t)`; FS_B uses the identical call),
so they are exactly the images the historical run drew first. All of them belong to the arrival dataset available
before update 1; with K <= floor(n_t / 8) batches they are distinct (first epoch, no replacement).
```

### `exps/khang/nl_ret_02/probe.py`

```text
NL-RET-02 G1: causally timed, no-update probes at every task boundary s -> s+1 (FRESH_PREUPDATE_PROBES).

For each (seed, arm, s): restore theta_s (SHA-verified copy), M_s (Replay-24 members held at the end of s), the incoming
task's probe images (first K sampler batches of stage s+1, see common.py) and compute, with NO optimizer and NO
parameter update:
  gradient   g_new (probe images), g_b1 (exact first training batch: 8 incoming + 8 replay), g_c (members of each old
             category c), g_rep = sum_c (n_c / N) g_c; normal loss = global_cosine (== the iteration-0 training loss,
             hm p = 0), bf16 autocast + FP32 linear-attention core as in training, micro-batches of 8 weighted
             len(xb)/len(x) as in training, dropout disabled (eval) for determinism
  geometry   frozen-encoder features of the probe images vs lawful replay members (no nonmembers, no new memory)
  function   stage-s scores / losses of probe images and members (canonical R_D scorer, FP32)
  FS_B only  Q2 auxiliary quantities of stage s+1's first K host draws (Aux, unchanged): aux loss, ||g_aux||, cos with
             g_b1, EPS-attenuated norm-matched scale and dose, saturation, synthetic margins
Parameters are hashed before and after every state: any change aborts.

  python -m exps.khang.nl_ret_02.probe bench            (compute budget + label-free probe stability; no outcomes)
  python -m exps.khang.nl_ret_02.probe run --seed S     (needs PROBE_MANIFEST.json + SIGNAL_DICTIONARY lock)
```
