# exps/khang/nlcad/

## Module notes

Original module documentation, moved here so the source files stay short.

### `exps/khang/nlcad/analyze_05a.py`

```text
NLCAD-05A analysis (CPU only; no anomaly labels, no Stage D, no GPU).

  python -m exps.khang.nlcad.analyze_05a eligibility   # per-slow-event legal replay hosts after inner-batch exclusion, 7-15
  python -m exps.khang.nlcad.analyze_05a credit        # recorded one-step credits: phase/stage summaries, phi-space credit
  python -m exps.khang.nlcad.analyze_05a openloop      # CPU open-loop controller replay of recorded credit, penalty grid
  python -m exps.khang.nlcad.analyze_05a counterfactual

Eligibility needs no decoder: the fast loop's sampler consumes only its stage generator (Batches + one randperm per
iteration), independently of the controller, so the inner batch of every slow event can be reproduced exactly. The
reproduction is checked against the normal-query identities that the GPU recorder stored at the same events.
```

### `exps/khang/nlcad/anchor_06c.py`

```text
NLCAD-06C-ANCHOR: does an equilibrium-shifting intervention persist where path-shaping (REP-05) reverts?

NLCAD-06B-WASHOUT §9: REP-05's stage-7 old-normal benefit came back within one stage (arm-level reversion slope ~ -1).
REP-05 changes the path a stage takes; it leaves the stage objective, hence what the stage converges to, unchanged.
This experiment adds one fixed intervention that changes the objective of every stage: a function-space anchor on the
lawful Replay-24 members. No learned controller; normal images only.

Per seed in SEEDS, from that seed's SHA-verified R15 theta_6, stages 7-9 under that seed's exact R15 protocol:
  ID      the R15 trajectory (theta_7..theta_9 evaluated with the 06B probes; seed 2711: the bitwise-verified CL06B_ID run)
  REP-05  the NLCAD-06B post-step projection (alpha .5, the arm's own Replay-24 basis); seed 2711: CL06B_REP-05
  ANCHOR  training loss + LAMBDA * mean over the batch's replay rows of mean_maps(1 - cos(de, de_start)); de_start =
          the stage-start decoder's eval-mode FP32 outputs on that stage's Replay-24 members (refreshed at every stage
          start). The training-side outputs are the noisy train-mode outputs, exactly as the reconstruction loss pairs
          noisy decoder outputs with clean encoder targets. No projection: the ID operator only logs update statistics.

Commands: prereg | preflight | gate | eval-id --seed S | train --arm A --seed S | analyze | amend-eng.
```

### `exps/khang/nlcad/bank.py`

```text
Variant S synthetic bank: PTAG Q2 (DRAEM Perlin + DTD) and Q3 (CutPaste) anomalies generated from allowed
normal TRAINING hosts only, encoded once by the frozen DINOv2-reg encoder (deterministic, so caching is equivalent),
with masks mapped to the 28x28 patch grid of the 392x392 model input. No real defect image or label is used.

Hosts per (seed, category): the category's Replay-24 members over the whole stream (nested prefix of its fixed
buffer permutation, so every buffer member that will ever be replayed has synthetic versions) plus the first
CURRENT_HOSTS identities of a fixed seed-independent permutation (used while the category is the current task).
Access at stage s is enforced by `allowed(...)`: current-task hosts of the current category and the buffer members
of completed categories only.

  python -m exps.khang.nlcad.bank build --seed 2711      (GPU; after RH-01b frees it)
```

### `exps/khang/nlcad/closed_loop_06b.py`

```text
NLCAD-06B-MECH: closed-loop, per-step effective-update protection of the eight decoder attn.proj weights with FIXED
policies (protocols/task_nlcad_06b_closed_loop_mechanism.md). No learned controller, no slow objective, no labels.

Training is exps.khang.rh01.run.train_stage_guarded op for op (RH-01b R15 seed 2711; stages 7-9 from the SHA-verified stage-6
checkpoint; D4' numerics; same sampler and dropout seeds per stage, hard mining, global clipping, skip guard, StableAdamW
and WarmCosine rebuilt at every task, 667 steps), plus one operator applied right after every opt.step():

    Delta  = W_after - W_before                     effective update (Adam step + decoupled weight decay), per layer
    W_next = W_before + Delta - alpha (Delta U) U^T  projection arms (U: 768 x r orthonormal input basis, right side)
    W_next = W_before + beta_t Delta                 NORM-05, beta_t = ||Delta (I - 0.5 U_REP U_REP^T)|| / ||Delta||

Disclosed intervention: optimizer moments (exp_avg, exp_avg_sq, max_exp_avg_sq, step) are NOT touched; they keep the
history of the unprojected gradients. Biases and all other parameters follow the unmodified optimizer.

Memories (token-level uncentred second moments of the attn.proj inputs, trace-normalised per category, mean over old
categories, top-r eigenvectors at tau = 0.97 energy; FP32 eval-mode forward, FP64 accumulation, RNG forked):
  REP     causal: at every boundary, from the arm's OWN decoder state and the lawful Replay-24 members of that stage.
  ACQ     causal: task t's summary is written at the end of task t (24 of its training normals, at the arm's own
          theta_t; for t <= 6 the shared R15 trajectory); stage s uses the mean over t < s.  Stale by construction.
  ORACLE  NON-CAUSAL diagnostic: arm's own theta_{s-1} on 8 non-retained training normals per old task.
  RAND    fixed random orthogonal matrix per layer (seed RAND_SEED + layer index), first r columns, r = rank of the arm's
          own REP basis at that boundary (rank-matched; nested across stages).
Every arm also computes its own REP basis as a common yardstick for update statistics (training unaffected).

Measurements (normal-only, fixed sets, FP32, eval mode, RNG forked; stage start, every 128 steps, stage end): per-image
global-cosine loss, Dinomaly image score, p99 of the smoothed 256x256 normal map, pooled-output drift; on non-retained
old normals (DRF-01 held-out for bottle/carpet/hazelnut, 6 non-retained training normals otherwise; FORENSIC_06A
subsets), the current task's 16 training normals not used for any memory, and the stage's Replay-24 members.

  python -m exps.khang.nlcad.closed_loop_06b prereg          # CPU: lock config, rules, sources, checkpoints, sets
  python -m exps.khang.nlcad.closed_loop_06b preflight       # GPU (~5 min): loop parity, operator checks, timing, budget
  python -m exps.khang.nlcad.closed_loop_06b train --arm ID  # GPU: one arm, stages 7-9 (only after a PASS preflight)
  python -m exps.khang.nlcad.closed_loop_06b analyze         # CPU: paired comparisons and the predeclared decision
```

### `exps/khang/nlcad/controller.py`

```text
NL-CAD slow level: a compact blockwise update controller for the Dinomaly decoder.

Slow state phi (one scalar per decoder block) sets update multipliers
    a_b = exp(h_b) / mean_j exp(h_j),   h_b = c * tanh(phi_b),   c = log(2) / 2,
so mean_b a_b = 1 (no global learning-rate change), max_b a_b / min_b a_b <= 2, and phi = 0 gives a_b = 1 exactly
(identity controller). The fast level (deployed decoder) applies a_b to its optimizer update of block b; the slow
level learns phi on its own clock from the consequence of that update on an outer objective (one-step look-ahead
hypergradient; the base update direction is held fixed, so no Hessian is required):

    theta+_b = theta_b + Delta_b,  Delta_b = a_b * Delta_b^(a=1)
    dJ/da_b  = <grad_b J(theta+), Delta_b> / a_b
    dJ/dphi  = sum_b dJ/da_b * da_b/dphi + 2 * lam * phi
```

### `exps/khang/nlcad/forensic_06a.py`

```text
NLCAD-06A: can a compact old-normal memory identify the attn.proj update components that damage old-normal
functions?  Retrospective mechanism forensics on the RH-01b R15 seed-2711 identity checkpoints (CPU only; normal
features only; no anomaly label, no development AP, no GPU, nothing trained).

Layers: the eight decoder.{i}.attn.proj Linear layers, y = x W^T + b, W in R^{768x768}. An input basis U (768 x r)
acts on the input side:  Delta W_protected = Delta W - alpha * (Delta W U) U^T.

Update quantities (kept distinct):
  - effective stage change  Delta W_s = W_s - W_{s-1}: exact, from the SHA-verified checkpoints. It already contains
    every StableAdamW step of the stage, gradient clipping and decoupled weight decay (p *= 1 - lr*wd).
  - raw gradient G at W_{s-1} on the stage's first four slow-event batches (actual sampler indices), dropout off.
  - AdamW-preconditioned per-step updates: NOT available (no optimizer moments were saved and none are rebuilt).
    The pre-/post-optimizer projection difference is shown only for the analytic step-1 normaliser of a fresh Adam
    (g / |g|), on the actual raw gradient; it is labelled as such.
  - decoupled weight decay: exact per-stage multiplier prod_i (1 - lr_i * wd) from the recipe schedule.

Memories (all at tau-energy bases of token-level uncentred input second moments, trace-normalised per category):
  ACQ    causal: written once per task at its end, C_t(theta_t) on 24 of task t's training normals (data available
         then); the stage-s memory is the mean over tasks 1..s-1.  Stale by construction.
  REP    causal: refreshed at the start of stage s from the Replay-24 members at theta_{s-1}.
  ORACLE NON-CAUSAL forensic bound: theta_{s-1} activations of 8 non-retained training normals per old task.

Functional probe (open-loop, post hoc): the stage-end decoder with only the eight attn.proj weights edited. It ignores
the co-adaptation that per-step protection would induce in the other parameters; `revert_proj` (U = I, alpha = 1)
measures how much that matters.  Old-normal evaluation inputs: DRF-01 held-out normals of bottle/carpet/hazelnut and
6 non-retained, non-memory, non-oracle training normals of every other old task.  Current acquisition: 16 training
normals of task s not used for any covariance.

  python -m exps.khang.nlcad.forensic_06a plan      # writes the predeclared plan (states, configs, metrics, gate)
  python -m exps.khang.nlcad.forensic_06a run       # CPU, ~1.5 h, writes FORENSIC_06A_R15_2711.json
  python -m exps.khang.nlcad.forensic_06a decide    # applies the predeclared gate, writes FORENSIC_06A_DECISION.json
```

### `exps/khang/nlcad/forensic_06a_x.py`

```text
NLCAD-06A exploratory follow-up (outside the predeclared 06A gate; written after stage 7 of the main run was read).

The main probe edits theta_s, where every other parameter co-adapted to the full attn.proj change. Two CPU checks
separate co-adaptation from what the old-subspace component of the update does on its own:

X1  isolated graft at theta_{s-1}: only the eight attn.proj weights move, by dW P (inside the causal ACQ memory),
    dW (I - P) (outside), the full dW, or dW (I - P_rand) (rank-matched random complement). Everything else stays
    at theta_{s-1}, so no co-adaptation is present. Old-normal damage and current acquisition as in the main probe.
X2  raw-gradient decomposition at theta_{s-1}: the current-task half and the Replay half of the actual first
    slow-event batches, separately. Energy of each in U, and alignment of the update's U-component dW P with the
    replay descent direction -G_rep P (a "replay repair" component) and with -G_cur P.

Same subsets, memories, checkpoints and labels policy as exps.khang.nlcad.forensic_06a (normal images only).

  python -m exps.khang.nlcad.forensic_06a_x plan
  python -m exps.khang.nlcad.forensic_06a_x run
```

### `exps/khang/nlcad/forensic_blocks.py`

```text
Where does Replay-24 forget? Block transplant between two checkpoints of the RH-01b R15 identity (CPU only; held-out
normals and current-task training normals; no anomaly labels, no development data, no GPU).

  revert_b: theta_late with block b restored to theta_early  -> how much of the old-normal damage block b carries
  graft_b:  theta_early with block b taken from theta_late    -> how much damage block b's drift causes on its own
Both are also measured on the latest task's training normals (plasticity side). Proxies: the global-cosine loss and
the Dinomaly image score (R_D, top-1% of the smoothed map) on held-out normals, i.e. the "normal-score inflation" that
the RH-01 forensic analysis identified as the main AP-loss mechanism.

  python -m exps.khang.nlcad.forensic_blocks --seed 2711 --early 6 --late 15
```

### `exps/khang/nlcad/forensic_coverage.py`

```text
Does Replay-24 forget the old normals that its buffer does not cover? (CPU only; held-out normals, normal training
identities and the frozen encoder features; no anomaly labels, no development data, no GPU.)

Per held-out normal image i of an old category: the increase of its reconstruction loss between the stage the category
was acquired and the final stage (RH-01b R15 identity), against its feature-space distance to the nearest buffer
member (what replay rehearses) and to the nearest training identity (what joint training rehearses). The descriptor
is the token-mean of both encoder groups, cosine distance. A strong positive association with the buffer distance but
not with the training-set distance would say that coverage, not capacity, limits replay. It also tells how much a
diversity-aware (k-center) choice of the same number of members would reduce the buffer distance.

  python -m exps.khang.nlcad.forensic_coverage --seed 2711 --late 15
```

### `exps/khang/nlcad/forensic_interference.py`

```text
Can a compact, data-free memory of old normals predict which updates make Replay-24 forget them? (CPU only;
normal training identities, held-out normals and the RH-01b R15 checkpoints; no anomaly labels, no development data.)

For an old category c, the slow memory is the per-Linear-layer second moment of c's input activations, Sigma_l(c),
computed ONCE at the end of c's own task (stale afterwards, as a deployed method would hold it). For each later stage
s the first-order change of every layer's output on all of c's training identities is
  I_cov(s, c) = sum_l tr(dW_l Sigma_l(c) dW_l^T),   dW = theta_s - theta_{s-1}.
Compared predictors of the held-out normal loss increase of c at stage s:
  I_cov (covers every training identity of c, no images stored), and I_cov_r32 with Sigma truncated to its top-32
  eigenpairs per layer (the deployable size: about 3 MB in FP16 for all 34 layers),
  member loss increase (what replay of c's buffer members sees: the information Variant N's outer objective has),
  ||dW||^2 (update magnitude only).

  python -m exps.khang.nlcad.forensic_interference --seed 2711
```

### `exps/khang/nlcad/forensic_subspace.py`

```text
Feasibility of an NL "memory of the old gradient subspace" (Nested Learning, sec. 4.3) for the Dinomaly decoder
(CPU only; normal training features; no labels, no development data, no GPU).

For every Linear layer of the decoder at the RH-01b R15 checkpoint after the last pre-segment task, the input
activations of the completed tasks' normal training images define an old subspace U (energy threshold tau, as in
gradient projection memory). Weight gradients of a Linear layer are outer products with its inputs, so the fraction of
a later task's input energy inside U bounds how much of that task's update a projection would remove:
  ~1 -> projection freezes the layer for the new task (no plasticity);  ~0 -> nothing to protect.
Also reports the rank r(tau) per layer and the bytes of the stored bases (the persistent cost of such a memory).

  python -m exps.khang.nlcad.forensic_subspace --seed 2711 --stage 6 --images 32
```

### `exps/khang/nlcad/forensic_syn.py`

```text
NLCAD-04 Stage B: label-free synthetic-anomaly forensic on existing checkpoints (FP32, TF32 off, CPU or GPU; forward +
parameter gradients of fixed objectives; no training, no real defect label, no development image).

For every arm (ID, N, N1, F1, RND; seed 2711) and stage transition s-1 -> s (s = 7..15; the start of s = 7 is the shared
ID task-6 state), on the items a stage-s slow event may use (bank.allowed: the 16 current-task hosts and the stage's
Replay-24 members, both variants, both generators):

  - per item: synthetic-positive (coverage >= 0.5) and negative (coverage == 0) score means, item AUROC, the
    deterministic all-negatives ranking loss, and the 28x28 score map (float16);
  - per (generator, source) group: J = mean item ranking loss; its gradient at both ends; per-block first-order credits
    <grad_b J, Delta_b> with Delta = theta_s - theta_{s-1} (trapezoid predicted change vs actual change); per-block
    gradient norms and the Q2-vs-Q3 gradient cosine;
  - the normal reconstruction objective (global cosine) on 8 current + 8 Replay-24 normal training identities, for
    the signal-scale comparison.

  python -m exps.khang.nlcad.forensic_syn run [--threads 11] [--device cuda]   # one JSON per (arm, stage) cell; resumable
  python -m exps.khang.nlcad.forensic_syn summary                # results/hope_cad/nlcad/FORENSIC_SYN_SUMMARY.json
  python -m exps.khang.nlcad.forensic_syn deep                   # results/hope_cad/nlcad/FORENSIC_SYN_DEEP.json (maps)
```

### `exps/khang/nlcad/horizon_real.py`

```text
NLCAD-03 part B: the only long window that existing artifacts support is a whole stage (667 steps, one warm restart):
theta_{s-1} and theta_s are stored, intermediate states are not. For the NLCAD-01 Stage C run N (a ~ 1), per stage s:

  endpoint_b = <grad_b J(theta_s), theta_s - theta_{s-1}>     (= d/d alpha_b of the chord objective at alpha = 1)
  chord      J(theta_{s-1} + alpha * (theta_s - theta_{s-1})), alpha in {0.75, 0.9, 1, 1.1}   (forward only)

compared with the one-step slow-event signals recorded in that stage. The chord is NOT the training trajectory: it
answers "would a uniformly shorter displacement of this stage have lowered J", not "would a smaller learning rate".
Objectives: J_q (8 current identities of task s + 8 buffer members at stage s, fixed draw) and J_held (10 held-out
normals per development category). CPU only; normal data; no labels.

  python -m exps.khang.nlcad.horizon_real --run N_per_task_seed2711_from6
```

### `exps/khang/nlcad/horizon_toy.py`

```text
NLCAD-03 part A: is the endpoint-displacement signal a usable slow-level hypergradient over a K-step fast window?

Toy = the real Dinomaly decoder class at width 32 (4 heads, 21 tokens), FP64, CPU, on synthetic "categories"; the
real inner loop (hard-mined global-cosine loss with micro-batches, dropout, global clip 0.1, StableAdamW with AMSGrad,
per-tensor update clipping, decoupled weight decay, per-block lr = base * a_b), re-implemented functionally so the
whole window can be differentiated with respect to the block multipliers a. Per window of T steps it compares, for the
outer objective J(theta_T) (dropout off, global cosine):

  exact     dJ(theta_T(a))/da            autograd through the unroll (validated against central finite differences)
  endpoint  <grad J(theta_T), theta_T - theta_0>_b / a_b              the proposed long-horizon proxy
  onestep   <grad J(theta_T), theta_T - theta_{T-1}>_b / a_b          the NLCAD-01 slow-event signal
  online    sum_t <grad J(theta_t), theta_t - theta_{t-1}>_b / a_b    hypergradient-descent style sum (T outer passes)

Two outer objectives: J_q (current + replay queries: the NLCAD-01 normal look-ahead) and J_held (unseen samples of
the old categories: retention outside the buffer). Regimes: "restart" (fresh optimizer, warm-up learning rate, as at a
task start) and "mid@lr" (optimizer state carried from 60 steps on the task, constant lr inside the window).

  python -m exps.khang.nlcad.horizon_toy [--seeds 6] [--fd]
```

### `exps/khang/nlcad/lhrec.py`

```text
NLCAD-03 Phase 1, LH-REC: record-only long-horizon credits on the identity (Replay-24) trajectory.

The fast loop is the locked `exps.khang.rh01.run.train_stage_guarded`, called unchanged. Recording is attached through a
StableAdamW subclass (step() wrapped by a pre and a post hook) and a Batches subclass (remembers the last batch). Every
outer pass uses torch.autograd.grad (never touches .grad), dropout p = 0, a forked CPU/CUDA RNG and its own query
generator, so the trajectory must equal RH-01b R15 bitwise; that is checked against every stored R15 stage checkpoint
(hard stop on any difference). Nothing is learned and nothing feeds back.

Records (iteration i = 0-based optimizer step inside a stage; theta_i before step i, theta_{i+1} after it):
  every 8th step   J_q gradient at theta_{i+1}; credits <g_b, theta_{i+1} - anchor>_b for the 8-step window
                   (TBPTT-8) and, at their window ends, the K = 32/64/128 windows (anchors at multiples of K)
  every 32nd step  also: one-step credit (anchor theta_i), the pre-step J_q gradient at theta_i on the same queries
                   (first-order part <g_pre, Delta>), and the held-out-normal diagnostic credits (logged only)
J_q = global cosine on 8 current + 8 replay identities disjoint from the step's inner batch (BF16 autocast, FP32-core,
micro-batches of 8), as the NLCAD-01 normal look-ahead. Transient memory: CPU FP32 anchors for 8/32/64/128 plus the
one-step copy (at most 5 x 245.7 MB); GPU: the pre-step gradient is kept until the post hook (245.7 MB).

  python -m exps.khang.nlcad.lhrec prereg
  python -m exps.khang.nlcad.lhrec train
```

### `exps/khang/nlcad/objectives.py`

```text
Outer objectives for the NL-CAD slow level, evaluated at theta+ (after the fast step). Each call performs its own
backward (micro-batched, same autocast as training) so that parameter .grad holds grad J(theta+), and returns
{"loss": float, ...diagnostics}.

Variant N (NormalLookahead): Dinomaly's official global-cosine reconstruction loss on query identities that are
  disjoint from the fast step's inner batch, drawn only from the current task and the current Replay-24 buffer.
  No augmentation; a query identity is a different image, never a view of an inner image.
Variant S (SyntheticRanking): pairwise logistic ranking loss on synthetic anomalies (PTAG Q2 or Q3) generated from
  allowed normal hosts (current task or current buffer); synthetic masks only, never real defect labels. The other
  generator is evaluated without gradient as the cross-generator diagnostic.
```

### `exps/khang/nlcad/objectives_ret.py`

```text
NLCAD-05B retention-specific slow objective J_ret (new file; earlier objective files stay hash-locked).

Old-category, category-balanced, cross-image pairwise ranking on synthetic anomalies (Q3 trains, Q2 is a no-grad
diagnostic on the same host identities), evaluated at theta+ by the slow event of exps.khang.nlcad.fast:

    J_ret = mean_{c in C} mean_{h in H_c} mean_{p in P_h, n in N_c} softplus((s_n - s_p) / tau)
    N_c   = union_{h' in H_c} top-m_c background patches of host h',  m_c = ceil(n_neg / |H_c|)

C: old categories (completed tasks) with at least one usable host; H_c: Replay-24 members of c that are not in the
fast step's inner batch and have a synthetic view with a positive patch (one identity = one host, whatever its number
of synthetic variants; one view per host per event, drawn from the objective's own generator); at most max_hosts per
category. P_h: positive patches (coverage >= 0.5) of host h's view. With |H_c| >= 2 every positive meets negatives of
the other hosts (cross-image pairs); a single-host category contributes its within-image pairs only. The per-host
quota m_c keeps one host with a heavy background tail from filling N_c, and the category mean keeps one category from
dominating. No current-task term: acquisition is the fast level's job.

Exact gradient in two passes, so that categories coupled across micro-batches need not share one graph:
  1. no-grad forward of every selected view -> maps S; J(S) and G = dJ/dS on detached leaves (hard negatives selected
     here);
  2. per micro-batch: forward with grad, backward of <maps, G>. With a deterministic forward (dropout is off in the
     slow event) this is dJ/dtheta; the largest |maps_pass2 - S| is returned and checked by the caller.
Synthetic masks only; never a real defect image or label.
```

### `exps/khang/nlcad/objectives_s.py`

```text
NLCAD-04 Variant S outer objective (new file; exps/khang/nlcad/objectives.py stays byte-identical for the NLCAD-01/02
locks). Same pairwise synthetic-anomaly ranking loss as objectives.SyntheticRanking, with the two audit fixes:

  1. Host separation: synthetic hosts are disjoint from the fast step's inner batch (current indices ctx["ci"] and the
     buffer members behind ctx["ri"]); a synthetic item is a view of its host, so an inner host would let the
     look-ahead credit reward fitting that very image.
  2. Stratified sampling: n_current items whose host is a current-task host and n_replay items whose host is a buffer
     member of a completed task (default 8 + 8, two micro-batches: the query count and composition of Variant N).

Hosts are only ever drawn from `allowed` (bank.allowed: current-task hosts + the stage's Replay-24 members).
Synthetic masks only; no real defect image or label.
```

### `exps/khang/nlcad/retention_credit.py`

```text
NLCAD-05A record-only retention-credit harness.

The recorder copies the locked RH-01b fast loop locally so it can retain every
identity and optimizer invariant while recording several outer gradients.  No
recorded credit is applied to the trajectory.  It never reads anomaly labels
or invokes Stage D scoring.

Commands:
  python -m exps.khang.nlcad.retention_credit preflight
  python -m exps.khang.nlcad.retention_credit prereg
  python -m exps.khang.nlcad.retention_credit run [--device cuda]
  python -m exps.khang.nlcad.retention_credit summarize
```

### `exps/khang/nlcad/run.py`

```text
NL-CAD stream runner (Stage B/C; GPU). Runs one arm over a contiguous segment of the RH-01 15-task stream,
starting from an RH-01b R15 checkpoint (shared start) or from scratch, with the RH-01b data, Replay-24 buffer,
numerics (D4' FP32 linear-attention core) and seeds. The slow controller persists across task boundaries; the fast
optimizer is re-created per task exactly as in the Replay baseline.

Arms (one config each; nothing here is tuned on development labels):
  R   Replay-24 through the NL loop with no controller (must reproduce RH-01b R15)
  NR  Replay-24 without LR warm restart (one WarmCosine across the segment; moments reset per task)
  F   fixed blockwise profile: identical slow-event machinery and compute, learn=False
  N   learned controller, Variant N (normal look-ahead), slow clock K=32
  SC  SameClock: as N with K=1
  S   learned controller, Variant S (synthetic ranking look-ahead on one PTAG generator; the other is diagnostic)

  python -m exps.khang.nlcad.run --arm N --seed 2711 --start 6 --base per_task
```

### `exps/khang/nlcad/run_02.py`

```text
NLCAD-02 runner (protocols/task_nlcad_02_controller_penalty_revision.md, v2). Three bounded arms over the
nested segment (stages 7-15, seed 2711, RH-01b R15 task-6 start), launched through the unchanged Stage C runner:

  N1   arm N with wd_phi = 1e-5 (the only change from NLCAD-01 Stage C N)
  F1   arm F, phi fixed at the mean of N1's recorded phi over its slow events (retrospective fixed-profile diagnostic)
  RND  arm F, phi = s * centred N(0, I) draw (seed 4242), s matching F1's centred log-multiplier norm (one random draw)

  python -m exps.khang.nlcad.run_02 prereg              # before any NLCAD-02 GPU work; one-shot
  python -m exps.khang.nlcad.run_02 train --arm N1|F1|RND
  python -m exps.khang.nlcad.run_02 profiles            # after N1; one-shot
  python -m exps.khang.nlcad.run_02 lock                # after all three arms; before any NLCAD-02 score
```

### `exps/khang/nlcad/run_04.py`

```text
NLCAD-04 Stage C/D: one learned Variant-S arm (S1) and its evaluation. Nothing here runs automatically; `train`
needs the user's explicit launch approval after `prereg` has locked the configuration.

S1 = N1 (NLCAD-02: K = 32, lr_phi 0.05, lambda 1e-5, per-task fast optimizer, Replay-24, D4' numerics, seed 2711, stages
7-15 from the RH-01b R15 task-6 checkpoint) with exactly one change: the slow objective is the synthetic-anomaly ranking
look-ahead of exps/khang/nlcad/objectives_s.py (Q3 trains, Q2 is the cross-generator diagnostic; 8 current + 8 replay hosts,
disjoint from the inner batch). The fast objective, decoder, scorer, stream and sampler are unchanged.

  python -m exps.khang.nlcad.run_04 prereg      # CPU: config, sources, task, start checkpoint, bank, evaluation identities
  python -m exps.khang.nlcad.run_04 train       # GPU (approval required)
  python -m exps.khang.nlcad.run_04 lock        # before any score; then stage_d score/metrics/compare --run S1_...
  python -m exps.khang.nlcad.run_04 dynamics    # CPU: controller dynamics, parity, penalty vs signal, Q2/Q3 records
  python -m exps.khang.nlcad.run_04 compare     # CPU: S1 vs ID / N1 / F1 / RND (historical, descriptive)
```

### `exps/khang/nlcad/run_05b.py`

```text
NLCAD-05B: one learned retention-credit arm (RET1) and its evaluation. Nothing here trains automatically: `train`
needs the user's explicit launch approval after `prereg` has locked the configuration.

RET1 = the NLCAD-02 N1 machinery (locked controller.py and fast.py: K = 32, one-step look-ahead, Adam lr_phi 0.05,
bounded mean-1 nine-block multipliers, per-task fast optimizer, Replay-24, D4' numerics, seed 2711, stages 7-15 from
the RH-01b R15 task-6 checkpoint) with two changes fixed by NLCAD-05A, label-free:
  1. slow objective = J_ret (exps/khang/nlcad/objectives_ret.py): old-category, category-balanced, cross-image Q3 ranking on
     legal replay hosts outside the inner batch; Q2 on the same hosts is a no-grad diagnostic; no current-task term;
  2. controller penalty lambda chosen by the null-separated open-loop rule of exps.khang.nlcad.analyze_05a on the recorded
     one-step J_ret credit along the exact identity trajectory (`record` + `calibrate`), with an N1-likeness gate.
The fast objective, decoder, scorer, stream, sampler and evaluation are unchanged.

  python -m exps.khang.nlcad.run_05b scale       # GPU forward/gradient only on frozen identity checkpoints (no training)
  python -m exps.khang.nlcad.run_05b record      # GPU: J_ret credit on the exact identity trajectory 7-9 (no learning)
  python -m exps.khang.nlcad.run_05b calibrate   # CPU: lambda by the null-separated open-loop rule on RETREC credit
  python -m exps.khang.nlcad.run_05b preflight   # CPU: compute and storage ledger
  python -m exps.khang.nlcad.run_05b prereg      # CPU: lock config, sources, task, start checkpoint, bank, evaluation
  python -m exps.khang.nlcad.run_05b train       # GPU (approval required)
  python -m exps.khang.nlcad.run_05b lock        # before any score; then stage_d score/metrics/compare --run RET1_...
  python -m exps.khang.nlcad.run_05b dynamics    # CPU
  python -m exps.khang.nlcad.run_05b compare     # CPU: RET1 vs ID / N1 / F1 / RND (historical, descriptive)
```

### `exps/khang/nlcad/shock_audit.py`

```text
NLCAD full-stream optimization-shock audit (Job B of task_nlcad_06c_execution_and_shock_audit). CPU only.

Uses existing RH-01b R15 artifacts (seeds 2711, 2712, 2713; stages 1-15): the 50-step training-loss curves, the
recorded held-out normal losses, and the stage checkpoints. No training, no anomaly label, no AP.

Commands
  plan      write SHOCK_AUDIT_PLAN.json (rules and metrics; written before any full-stream summary is computed)
  evaluate  evaluate every R15 checkpoint theta_s on the normal eval images of categories 1..s (CPU, FP32, eval mode,
            the 06B `measure`), and record per-component parameter drift ||theta_s - theta_{s-1}||
  analyze   apply the plan -> SHOCK_AUDIT.json

Disclosure (also in the plan): the shock rule (50-step training-loss peak >= 1.5 x the preceding minimum) was chosen in
the NLCAD-06B-WASHOUT after inspecting stages 7-8 of seed 2711, and that phase already printed the peak ratios of all
15 stages of all three seeds and the bottle/carpet/hazelnut held-out changes of stages 7-15. The audit is therefore
exploratory and not blind to those quantities; it reuses the same trajectories and is no independent confirmation.
```

### `exps/khang/nlcad/stage_d.py`

```text
NLCAD-01 Stage D: native Pixel AP of a finished NL segment on the authorized development cohort (consumed P1
cohort: bottle/carpet/hazelnut, 60 images), paired with the RH-01b Replay segment from the same task-6 checkpoint.

Order (enforced): lock (configuration, sources, every checkpoint SHA, the comparison definitions) -> score -> metrics
-> compare. Single seed => descriptive only: image-bootstrap intervals are NOT training-seed variability.

  python -m exps.khang.nlcad.stage_d lock    --run N_per_task_seed2711_from6
  python -m exps.khang.nlcad.stage_d score   --run N_per_task_seed2711_from6 [--identity-too]
  python -m exps.khang.nlcad.stage_d metrics --run N_per_task_seed2711_from6
  python -m exps.khang.nlcad.stage_d compare --run N_per_task_seed2711_from6
```

### `exps/khang/nlcad/washout_06b.py`

```text
NLCAD-06B-WASHOUT: why does REP-05's stage-7 old-normal protection vanish at stage 8? CPU-only, read-only forensics.

Inputs (read only, hash-checked where 06B recorded a hash): DECISION/ANALYSIS_06B, the CL06B run records (BASE,
STAGE7-9 with the 128-step probes and block displacements), STEPSTATS7-9 (per-step attn.proj update statistics), the
CL06B stage checkpoints and the R15 theta_6..theta_9 checkpoints.

Recomputed, because 06B did not save them: the stage-boundary REP bases (each arm's own theta_{s-1}, that stage's
Replay-24 members, tau .97) with the locked closed_loop_06b code (rep_cov, bases), FP32 forward on CPU instead of the
GPU. Validated against the logged ranks and replay-covariance captures, and by the REP-10 identity (alpha = 1 leaves no
stage displacement inside its own basis). Optimizer moments, per-step update vectors and gradients were never saved and
are not reconstructed. No training, no CUDA, no anomaly labels. Writes WASHOUT_06B.json (create-exclusive).

Uncertainty: category-stratified image bootstrap (closed_loop_06b.strat_boot, B = 1e4, seed 6062). It covers image
sampling given one trajectory per arm; it says nothing about trajectory or seed variability.
```
