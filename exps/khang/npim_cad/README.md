# exps/khang/npim_cad/

## Module notes

Original module documentation, moved here so the source files stay short.

### `exps/khang/npim_cad/evaluate_dev.py`

```text
EXP-NPIM-00 Stage E authorization gate (no evaluator in NPIM-00).

The anomaly-development evaluator is deliberately NOT implemented in
EXP-NPIM-00.  Anomaly labels and masks are protected evidence: reading them
requires a separate, explicit authorization and a frozen score lock.  This
module exists only to enforce that gate and to make an accidental run fail
closed.

A future authorized evaluator must, before reading any mask:

1. name the formally admitted exposed-DEV cohort and its raw-image/checkpoint
   lineage;
2. freeze periods, lambda, rank, projection/seed, mixture, score type, image
   score, writer checkpoint, controls and the exact AP implementation;
3. generate and SHA-256-lock prediction arrays *without* labels;
4. only then open numerical masks, and never rerun/rescore a consumed cohort.

Required authorization schema (all fields mandatory)::

    {
      "experiment": "EXP-NPIM-00",
      "authorized": true,
      "authorized_by": "<human owner>",
      "authorized_utc": "YYYY-MM-DDTHH:MM:SSZ",
      "protocol_sha256": "<current exps/khang/npim_cad/protocol.md sha256>",
      "cohort_manifest_path": "<path>",
      "cohort_manifest_sha256": "<sha256>",
      "score_lock_sha256": "<sha256 of the label-free prediction lock>",
      "purpose": "<one sentence>"
    }

Nothing is written and no image is opened by this module.
```

### `exps/khang/npim_cad/forensic/decompose.py`

```text
Exact NPIM mixture/residual decomposition for EXP-NPIM-02.

For ready levels l with fixed weights omega_l summing to one:

    yhat = sum_l omega_l W_l k
    r    = y - yhat = sum_l omega_l r_l
    s    = ||r||^2/d
         = sum_l omega_l^2 s_l
           + (2/d) sum_{l<m} omega_l omega_m <r_l, r_m>

This module computes the identity, per-level scores, pairwise residual dot
products/cosines, and the effective linear map sum_l omega_l W_l.  It is
read-only and never updates a state.
```

### `exps/khang/npim_cad/forensic/run.py`

```text
CLI for EXP-NPIM-02 forensic diagnostics.

Subcommands:
  reconstruct  one frozen re-encode of the 60 admitted DEV images + parity
  analyze      per-level/cross-term/defect/capacity/spatial analyses
  all          both, in order

All subcommands are default-deny and require --allow-consumed-dev.  No training,
no parameter update, no mask enters a predictor.
```

### `exps/khang/npim_cad/npim01_evaluate.py`

```text
EXP-NPIM-01: sealed development evaluation of the NPIM-CAD predictive memories.

Two deliberately separate subcommands:

* ``predict`` (E1): verifies the frozen contract, encodes each of the 60 admitted
  DEV images at most once to obtain pre-attention ``Z`` and block-8 ``Y``,
  scores only categories admitted at each boundary, checks read-only state/RNG,
  then atomically seals ``predictions.pt`` + ``predictions_seal.json``.
  **It never reads a numeric mask.**
* ``metrics`` (E2): refuses unless the E1 seal exists and its SHA-256 matches,
  then opens native masks for the same 60 identities and computes native Pixel
  AP, Image AUROC, paired bootstrap, retention and diagnostics.

Both subcommands are default-deny and require the explicit
``--allow-consumed-dev`` flag.  No category ID is passed to the scorer; no model
is updated; no retraining, C4, coreset or retrieval method is used.
```

### `exps/khang/npim_cad/preflight.py`

```text
EXP-NPIM-00 Stage A/B preflight.

Checks, in order:

1. repository identity and dirty-tree state (read-only Git inspection);
2. environment and device facts;
3. frozen checkpoint existence and SHA-256 identity;
4. pre-attention hook identity and architecture preconditions;
5. block-8 ``Y`` parity against the immutable historical caches;
6. the decisive target-leakage oracle: perturbing only the raw 8x8 patch ``p``
   must leave ``key_p`` unchanged, bitwise for the CPU oracle, while ``Y`` may
   change and deep neighbour/CLS tokens are demonstrably contaminated;
7. autograd dependency of ``key_p`` on target-patch pixels (exactly zero);
8. vectorised leave-one-out vs loop oracle, patch-edge handling and numerical
   degeneracy;
9. normal-only data availability (writer stream + 59 normal witnesses), with no
   anomaly label or mask ever opened;
10. optional bounded CUDA smoke with VRAM accounting.

Writes one exclusive JSON manifest.  It does not train, score anomalies or
modify existing files.
```

### `exps/khang/npim_cad/run_normal.py`

```text
EXP-NPIM-00 Stage D: one bounded, normal-only writer pilot.

Consumes exactly the pre-existing resolved P0c writer order
(bottle 100 -> carpet 100 -> hazelnut 100 -> bottle 50 = 350 normal
``train/good`` images), fits C1/C2/C3 on the SAME events, saves immutable
states at 100/200/300/350, and evaluates ONLY normal witnesses (59
content-disjoint normal probe rows).

It never opens an anomaly image, label, mask, sealed payload or official-test
path.  It does not produce Image AUROC / Pixel AP; Stage E requires separate
authorization.
```

### `exps/khang/npim_cad/uncertainty/cohort.py`

```text
Normal-only calibration cohort for EXP-NPIM-03.

The only eligible source is the 59 P0c `probes` (all train/good).  They are
content-disjoint from the 350 writer images and the P1 DEV/sealed identities
(prior NPIM-01 audit), and were previously used only for NPIM-00 normal
telemetry.  No P1 DEV image or mask is opened here.

Split rule (frozen): within each category, sort by raw_png_sha256; first
floor(n/2) are fit, remaining are the normal-only witness set.  Category is used
only for causal eligibility and this split, never as a scorer input.
```

### `exps/khang/npim_cad/uncertainty/math_contract.py`

```text
EXP-NPIM-03 mathematical contract and counterexample oracles.

No anomaly data and no model state are involved.  The functions here establish:

* the Gaussian NLL/Mahalanobis identity and its determinant caveat;
* Neyman-Pearson optimality only for the known covariance-scale family;
* the noncentral-chi-square mean-shift geometry;
* explicit counterexamples where diagonal whitening ties or loses to L2;
* the adversarial epsilon model with an analytic LRT AUC and a simulated
  whitened/L2 comparison;
* correlated, multimodal and coincident null cases.

These are mathematical diagnostics, not NPIM anomaly results.
```
