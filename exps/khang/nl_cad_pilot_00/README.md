# exps/khang/nl_cad_pilot_00/

## Module notes

Original module documentation, moved here so the source files stay short.

### `exps/khang/nl_cad_pilot_00/nnx.py`

```text
Certified exact nearest-neighbour search for SCRC (Euclidean, metric-induced, leave-image-out), CPU or CUDA.

The canonical oracle is ``exps.khang.nl_sgm_01a.exact.nn`` (CPU, unchanged). ``certified_nn`` reproduces its loop
structure (q_chunk 1024, r_chunk 32768, FP32 addmm screen, per-query band, FP64 direct-difference reference, lowest-id
tie-break) so that, for the identity metric on CPU, its screen values, candidate sets, distances and ids are bitwise
identical to the oracle (tested). Generalisations:

1. Metric screen. With z = M^{1/2} x (FP64, rounded once to FP32), the screen runs in z-space. The reference distance
   is D_M(q, y) = || (q - y) - U (c * U^T (q - y)) || evaluated in FP64 from the *raw* FP32 vectors. Let D' be the
   exact Euclidean distance of the rounded z vectors. Then |D' - D_M| <= eta_q with
       eta_q = u32 (||z_q|| + R_z)(1 + 1e-6) + 16 gamma_{d+k}(u64) (k + 1)(||x_q|| + R_x)
   (one FP32 rounding per coordinate plus a deliberately loose FP64 transform/reference term). If y* minimises D_M,
   D'(y*) <= min D' + 2 eta_q, so D'(y*)^2 <= min D'^2 + 4 eta_q (||z_q|| + R_z) + 4 eta_q^2 =: min D'^2 + extra_q.
   Adding extra_q to the oracle band keeps every D_M minimiser in the candidate set. For the identity metric
   (all c == 0) z == x bitwise and D' == D_M is the oracle reference, so extra_q = 0 exactly.
2. Exclusion by key (leave-image-out residuals): pairs with q_key == row_key are masked to +inf in the screen and
   never become candidates.

Assumption inherited from the oracle: the GEMM uses ordinary FP32 arithmetic (no TF32 / reduced precision / Strassen).
``screen_error_ratio`` measures the actual screen error against the bound on the device in use.
```

### `exps/khang/nl_cad_pilot_00/p0_real.py`

```text
NL-CAD-PILOT-00 P0 — real-feature mechanical checks and cost measurements (normal train features only).

    python -m exps.khang.nl_cad_pilot_00.p0_real stream      # real fast-level stream on canonical C2-DOM DOM_PQ_B2 banks
    python -m exps.khang.nl_cad_pilot_00.p0_real t6          # gamma=0 bitwise recovery, union consistency, metric exactness
    python -m exps.khang.nl_cad_pilot_00.p0_real bench       # inference latency CPU/GPU, FP32 parity, backbone, readout
    python -m exps.khang.nl_cad_pilot_00.p0_real visa        # size-realistic VisA-train union bank latency
    python -m exps.khang.nl_cad_pilot_00.p0_real metacost    # P5 fallback rates on real data; ES cost components
    python -m exps.khang.nl_cad_pilot_00.p0_real ledger      # end-to-end persistent byte ledger (+ backbone)

Custody: a Python audit hook refuses any open() of a path containing a forbidden pattern (test features, test
directories, masks, ground truth, C2-DOM evaluation cells, dataset manifests listing test data) and records every
project file opened; loaders also log explicitly. Data read: CALM-02 MVTec/VisA ``*_train.pt`` (normal train images),
C2-DOM DOM_PQ_B2 stream checkpoints (built from MVTec train normals), the R15 identity protocol, the ViT-B/8 weights.
Canonical C2-DOM code and artifacts are imported/read only; nothing under the C2-DOM directory is written.
```

### `exps/khang/nl_cad_pilot_00/scrc.py`

```text
SCRC core for NL-CAD-PILOT-00 P0 (spec: protocols/plans/nl_cad_design_00_spec.md, sections 2-5).

Levels implemented here (Level 0, the C2-DOM DOM-PQ bank, is used read-only and never modified):

* Level 1 (fast): K_t = U diag(lam) U^T, U in R^{d x r} orthonormal, lam >= 0, r = 32. One update per task boundary,
  the exact minimiser of 0.5||K - C_hat||_F^2 + 0.5 rho ||K - K_prev||_F^2 over PSD rank <= r:
  K_t = Pi_r((C_hat + rho K_prev) / (1 + rho)), computed by the FP64 thin SVD of
  B = [sqrt(rho/(1+rho)) U_prev diag(lam_prev)^{1/2}, ((1+rho) m)^{-1/2} R^T].
* Level 2 (slow) interface: theta = (theta_rho[4], theta_tau, theta_gamma); rho_t = 64 sigmoid(theta_rho . h_t),
  h_t = [1, log(1+t), log(1+nu_t), log a_t]; tau_t = exp(theta_tau) tr(K_t)/r; gamma = 2 sigmoid(theta_gamma).
  Fixed policies of the preregistered controls (cumulative rho = t-1, latest rho = 0, constant) share the interface.
* Score: s(x) = min_y ||M^{1/2}(x - y)||, M^{1/2} = (I + K/tau)^{-gamma/2} = I - U diag(c) U^T,
  c_i = 1 - (1 + lam_i/tau)^{-gamma/2}.

Persistence and precision contract (P0 decision, recorded in the P0 report):
* Persistent fast state = U FP32 [d, r] + lam FP32 [r] (98,432 B). Slow state = 6 FP32 + int64 counter (32 B).
* Working precision is FP64. The canonical FP64 reconstruction of a persisted state is
  U64 = Q of the QR factorisation of U32 (columns with lam > 0; sign fixed so diag(R) > 0), lam64 = lam32.
* Every update consumes the reconstruction of the persisted previous state and immediately persists its own
  result, so an interrupted-and-reloaded stream is bitwise identical to an uninterrupted one.
```
