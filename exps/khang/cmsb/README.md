# exps/khang/cmsb/

## Module notes

Original module documentation, moved here so the source files stay short.

### `exps/khang/cmsb/bc.py`

```text
CMS-B S3: task-boundary fast-to-slow consolidation (protocols/reports/cmsb_s3_plan_2026_11_19.md §2).

Two separate rank-8 LoRA adapters on the frozen BASE decoder (never summed):
  slow theta_s : persistent, deployed (1 decoder pass); persistent StableAdamW O_s (NL §4.5)
  fast theta_f : per task; copied from theta_s at task start (Eq. 28, copy form), 300 steps on current FIT
Boundary consolidation (slow level, once per task, K_c inner steps):
  L_c = L_fit(theta_s; x_c) + 1[t>1] L_fit(theta_s; x_r) + lam_T * L_T(theta_s; x_c)
  L_T = surprise-weighted mean_p (1 - cos(sg(D_{theta_f*}(x_c))_p, D_{theta_s}(x_c)_p))   (fast expert = frozen teacher)
then reservoir write (task t FIT, JPEG q100, byte-capped) and fast reset. lam_T = 1 (BC-CMS) or 0 (BC-REPLAY control).
```

### `exps/khang/cmsb/cms.py`

```text
CMS-B core: a Continuum Memory System of LoRA levels on the frozen BASE decoder (NL §7.1, Eq. 70-74).

Every adapted Linear computes  y = W0 x + sum_l B_l A_l x  over the ACTIVE levels (head-wise CMS, Agg = sum).
Level l has its own update period C_l (Eq. 71: gradients are accumulated over C_l fast steps and applied once),
its own context (current-task stream, optionally a bounded replay reservoir), its own optimizer and its own reset
rule. Knowledge moves between levels through backpropagation in a shared forward pass (§3.3) and through
re-initialisation of the fast level at the end of its context (Eq. 72).

Inference (task-free, bounded): min over two passes, slow-only and all levels.
Memory is constant in the number of tasks: one (A, B) pair per level per site, plus the replay reservoir.
```

### `exps/khang/cmsb/s0.py`

```text
CMS-B S0: bounded-memory references and synthetic-proxy check (protocols/task_cms_bounded_00.md).

No training. Scores sealed detectors only:
  F-archive = VBENCH final.pt, task-free min over 12 experts (unbounded memory, O(T) passes)
  F-last    = VBENCH final.pt, archive[-1] only (one continually trained LoRA: bounded, single level)
  TCS-00 chains (6) = min over experts, for the proxy-validity check against their sealed VisA-DEV cells.

    python -B -m exps.khang.cmsb.s0 lock
    python -B -m exps.khang.cmsb.s0 execute --owner-authorized
```
