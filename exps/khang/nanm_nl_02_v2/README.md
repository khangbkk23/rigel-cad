# exps/khang/nanm_nl_02_v2/

## Module notes

Original module documentation, moved here so the source files stay short.

### `exps/khang/nanm_nl_02_v2/core_v2.py`

```text
NANM-NL-02 Stage 0 v2 — fast-optimizer layer and v2 byte ledger.

Registration: protocols/task_nanm_nl_02_stage0_v2.md (amends v1 protocols/task_nanm_nl_02_stage0.md; ONLY the fast
optimizer changes). The v1 objective, init, keys, W, roles, evaluator and gates are imported unchanged from
exps/khang/nanm_nl_02/core.py (read-only, hash-locked by v1 PREREG_LOCK.json).

Optimizers (all with the v1 determinant backtracking: the proposed update is halved up to 10 times until det A > 0 and
log|det A| finite, otherwise the step is rejected and phi is unchanged):
  O0 'sgd'  : v1 plain SGD, delegated to core.sgd_step (bitwise regression oracle).                       state 0 B
  O1 'adam' : Adam (beta1 0.9, beta2 0.999, eps 1e-8, bias-corrected, no weight decay). Moments (m, v) for P and Q and
              the step counter persist across task boundaries and are charged.                           state 2*PHI_B + 8 B
  O2 'sign' : stateless sign descent  dphi = -lr * sign(g)  (element-wise normalised SGD).                 state 0 B
A non-finite gradient rejects the step before any moment update (counted as nonfinite).
```

### `exps/khang/nanm_nl_02_v2/run.py`

```text
NANM-NL-02 Stage 0 v2 driver (optimizer correction). Registration: protocols/task_nanm_nl_02_stage0_v2.md.

    PYTHONPATH=$PWD $PY -B -m exps.khang.nanm_nl_02_v2.run audit     # v1 lock intact, DESIGN custody, hashes -> AUDIT_V2.json
    PYTHONPATH=$PWD $PY -B -m exps.khang.nanm_nl_02_v2.run select    # DESIGN: checks, optimizer/lr, EWC c, EMA decay -> DESIGN_V2_SELECTION.json
    PYTHONPATH=$PWD $PY -B -m exps.khang.nanm_nl_02_v2.run design    # DESIGN: all arms, common start, decomposition, gates -> DESIGN_V2_RESULTS.json
    PYTHONPATH=$PWD $PY -B -m exps.khang.nanm_nl_02_v2.run lock      # PREREG_V2_LOCK.json (create-exclusive)
    PYTHONPATH=$PWD $PY -B -m exps.khang.nanm_nl_02_v2.run phase0b   # refuses unless PHASE0B_V2_AUTHORIZED exists and the v2 lock verifies

The v1 modules exps/khang/nanm_nl_02/{run,core}.py are imported read-only (they stay hash-locked by v1 PREREG_LOCK.json).
Writes only results/hope_cad/nanm_nl_02_v2/ (E:). Only the 4 DESIGN caches are opened by audit/select/design (asserted).
```
