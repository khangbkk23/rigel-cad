# exps/khang/nar_pilot_00/

## Module notes

Original module documentation, moved here so the source files stay short.

### `exps/khang/nar_pilot_00/core.py`

```text
NAR-PILOT-00 core: Nested Acquisition Rule under structural retention (model-agnostic; no dataset access).

Spec: protocols/plans/nl_cad_final_paradigm_spec.md. Prereg: protocols/plans/nar_pilot_00_prereg.md.

Level 0 (fast, every step)   a = {(A_g, B_g)}: rank-r increments on frozen linear maps, W_g = W_g^0 + B_g A_g.
                             a_{k+1} = StableAdamW step with group learning rate  lr(k) * exp(lam_g).
Level 1 (slow, every m steps) lam_g <- clamp(lam_g - eta_lam * cos(grad_g L_cred(a_k), a_k,g - a_{k-m},g)):
                             normalized displacement surrogate for a hypergradient, not an exact multi-step
                             derivative through StableAdamW moments, clipping, or the fast trajectory.
Level 2 (slowest, per task)  phi <- phi + beta * (a_T - phi): Reptile recurrence on the fast initialisation.
Retention is structural: a deterministic eval-mode expert with the same frozen base and finished a_c is unchanged.
Task-agnostic aggregation can still change when new experts are added.
With eta_lam = 0 and beta = 0 the procedure is the fixed-rule learner (StableAdamW from the fixed initialisation).
```
