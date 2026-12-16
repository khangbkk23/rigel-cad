# exps/khang/nl_align_01/

## Module notes

Original module documentation, moved here so the source files stay short.

### `exps/khang/nl_align_01/g1.py`

```text
NL-ALIGN-01 G1: adaptive Goodhart test of the synthetic ranking objective on the R15 trajectory.

Stages 7-9 (leather, metal_nut, pill) from the verified RH-01b R15 stage-6 checkpoints, seeds 2711-2713.
No learned controller.

Arms (shared R15 stage-6 start; same data, Replay-24 identities, stage seeds, optimizer, clipping, schedule):
  ID    R15 itself (hash-verified RH-01b stage 7-9 checkpoints). This runner's identity path must reproduce
        R15 stage 7 bitwise (`parity`) before any other arm runs.
  FS_A  fixed synthetic-gradient optimizer; training generator Q3 (CutPaste), Q2 diagnostic only.
  FS_B  the same with training generator Q2 (Perlin+DTD), Q3 diagnostic only.
  CN    compute-matched conventional control. Same extra forward/backward and norm-matched mixing on the same
        sampled hosts, but the auxiliary gradient is the official normal training loss on their CLEAN images.
  FP    fixed-profile update rule: historical NLCAD F1 block multipliers, normal objective only.
        Seed 2711 is the existing F1 run (hash-verified); seeds 2712/2713 are run through
        exps.khang.nlcad.fast.nl_train_stage, the code that produced F1.

Auxiliary step (every fast step, K_SYN = 1), at the same decoder state:
    g = g_N + RHO * ||g_N|| / ||g_aux|| * g_aux
then the unchanged clip-to-0.1 and StableAdamW step. g_aux is computed with dropout disabled inside a forked RNG,
and hosts are drawn from a generator of its own. The fast data/dropout stream is therefore identical across arms.

Host custody: bank hosts of each category are split OPT/DIAG by position parity (current-host list, overriding
the category's buffer-permutation prefix). Gradients only use OPT hosts lawful at the stage (nlcad.bank.allowed).
Every G1 synthetic measurement uses DIAG hosts only, for both generators.

  python -m exps.khang.nl_align_01.g1 prereg | parity | seal | decide | real
  python -m exps.khang.nl_align_01.g1 train --arm FS_A --seed 2711
  python -m exps.khang.nl_align_01.g1 diag  --arm FS_A --seed 2711
```

### `exps/khang/nl_align_01/g2.py`

```text
NL-ALIGN-01 G2: a genuine two-level Nested Learning mechanism on the R15 trajectory.

Runs ONLY if G1 = OBJECTIVE_OPTIMIZATION_TRANSFER_SUPPORTED. Written and preregistered before the G1 decision existed.

Fast level  theta (R15 decoder, StableAdamW unchanged, R15 data/replay/seeds), per fast step t:
            g = g_N + rho_t * ||g_N|| / ||g_G|| * g_G,   g_G = Q3 (CutPaste) ranking gradient on lawful OPT hosts
Slow level  psi, with the bounded state-dependent operator
            rho_t = RHO_MAX * sigmoid(psi . h_t),  h_t = [1, cos(g_N, g_G), t / iters]   (psi = 0 -> rho = 0.25 = FS_A)
            on its own clock H with delayed credit:
            psi <- Adam(psi, dJ/dpsi),  J = Q3 ranking loss at theta_{j+H} on FRESH lawful OPT items
            dJ/dpsi_k ~ <grad J(theta_{j+H}), U_k>,  U_k = sum_{t in window} (d rho_t / d psi_k) * u_t
            u_t = d theta_{t+1} / d rho_t ~ -lr_t * c_t * (||g_N||/||g_G||) * g_G / denom_t
            (c_t: clip factor; denom_t: StableAdamW's AMSGrad denominator after the step; first-order truncation)
Q2 (Perlin+DTD) is never used for gradients or slow updates. It is measured only on DIAG hosts afterwards, as in G1.

Arms:
  NL     H = 32, psi in R^3, persists across task boundaries
  SC     same-clock control: H = 1 (credit at theta_{t+1} after every fast step)
  RESET  NL with psi and its Adam state reset at every task boundary (slow-state-reset ablation)
  CLO    conventional learned optimizer: scalar hypergradient-descent on rho (psi = [bias]), H = 32
Controls reused from G1 without rerunning: ID (R15), FS_A (= the no-slow-learning ablation, psi frozen at 0), FP.

  python -m exps.khang.nl_align_01.g2 prereg | seal | decide   (descriptive real-AP scoring is added only if G2 runs)
  python -m exps.khang.nl_align_01.g2 train --arm NL --seed 2711
  python -m exps.khang.nl_align_01.g2 diag  --arm NL --seed 2711
```

### `exps/khang/nl_align_01/g2_audit.py`

```text
NL-ALIGN-01 G2 hypergradient audit: the first-order delayed credit vs central finite differences (label-free).

Seed 2711, stage 7 (leather), from the verified R15 stage-6 checkpoint, slow window [96, 128) with H = 32. Every run
replays the identical fast data/dropout stream (the identity path is bitwise-deterministic, G1 PARITY.json), with
rho = 0.25 (psi = 0) before step 96. Inside the window psi = delta. The slow optimizer is frozen.
J(theta_128) is the Q3 ranking loss on one FIXED set of lawful OPT items with a re-seeded negative sampler.

  estimate_k = the analytic dJ/dpsi_k of the psi = 0 run (exactly what g2.train_stage feeds the slow optimizer)
  fd_k       = (J(psi = +eps e_k) - J(psi = -eps e_k)) / (2 eps),  eps = 0.5
  noise      = |J(psi = 0) - J(psi = 0, repeated)|

Registered rule (G2_AMENDMENT_1): component k is significant iff |J+ - J-| > max(4 noise, 1e-6).
  PASS               >= 1 significant component and sign(estimate_k) = sign(fd_k) for every significant k
  SIGN_FAILURE       a significant component disagrees in sign -> the credit is invalid; G2 training is blocked
  CREDIT_BELOW_NOISE no significant component -> G2 proceeds, flagged (the slow level cannot see its own effect)

  python -m exps.khang.nl_align_01.g2_audit
```
