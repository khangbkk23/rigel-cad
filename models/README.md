# models/

## Module notes

Original module documentation, moved here so the source files stay short.

### `models/__init__.py`

```text
Models package for continual learning experiments.

Keep this module lightweight so importing a specific submodule like
models.meta_nath_core does not eagerly import unrelated legacy modules.
```

### `models/acc_gating.py`

```text
ACC Gating decides whether a Test-Time Training update is safe enough
to consolidate into Slow Memory / Coreset.

Math (instruction_CAD.md):
    ACC = cos_sim(z_updated, z_original) - H_term
    H_term = ||z_updated - z_original|| / d
    Approve if ACC > tau (default tau = 0.25)

Theory references:
    - "Social Welfare Optimization..." (2512.07453v2)
    - "Agent Behavior in Continual Learning" (2512.07462v2)
```

### `models/cadic_coreset.py`

```text
CADIC Incremental Coreset - Slow Memory for Meta-NATH CAD.

System role:
    - single Unified Memory Bank across all tasks, without per-task fragmentation
    - Max ~1000 entries, bounded VRAM
    - incremental update via CADIC Eq. 1-6
    - image-level and pixel-level anomaly scoring via CADIC Eq. 8-9
    - stores patch_embeddings for pixel-level anomaly maps

VRAM estimate:
    1000 entries x 256 patches x 768 dim x 4 bytes ~= 786 MB
    -> safe for RTX 3050 Ti (4GB) and Jetson Orin NX (8-16GB)
```

### `models/cbp.py`

```text
Conservative Continual Backprop helpers for Phase 3.

The first Phase 3 path uses this as monitor-only by default. Reset can be
enabled later once N2B-NC drift behavior is understood.
```

### `models/feature_extractors/cadic_vit_v1.py`

```text
Strict feature-extractor adapter for the CADIC protocol foundation.

This adapter intentionally has no fallback backbone.  The CADIC paper names a
ViT-Base-Patch8-224 pretrained on ImageNet-21k, but does not publish a
checkpoint identifier in the local paper.  A run therefore has to supply an
explicit checkpoint and identity metadata instead of silently substituting
DINOv2, ViT-B/16, or random weights.
```

### `models/hope_cad/continuum_memory.py`

```text
Sequential, scheduled MLP memories with explicit image-event commits.
The MLP geometry, image clock, and plain-gradient update are project choices.
The CMS equations leave the task objective and optimizer error term open.
```

### `models/hope_cad/npim_cad.py`

```text
NPIM-CAD detector: multi-clock predictive innovation memory with a read-only readout.

EXP-NPIM-00 scope (handoff sections 3.4, 4, 5 and 8):

* three rank-64 linear predictors at image-event periods 1 / 16 / 128 for the
  hypothesis arm (the same class also represents the one-level / same-frequency
  matched controls);
* fixed, registered mixture weights over *ready* levels only;
* L2 innovation score ``mean_j (y_j - yhat_j)^2`` by default;
* optional fused-residual diagonal normalisation, disabled unless a normal-only
  correctness gate is explicitly requested;
* ``score()`` is read-only: it must not change weights, pending statistics,
  ready flags, counters or RNG state;
* ``commit_normal_image()`` is an atomic normal-only transaction with snapshot
  rollback on failure.

This module never receives category IDs, image labels, masks, task boundaries
or evaluation-specific calibration.
```

### `models/hope_cad/npim_context.py`

```text
Leakage-safe pre-attention context for NPIM-CAD (EXP-NPIM-00).

This module is deliberately independent of the existing HOPE-CAD, ECAD, CCNM
and ContCore implementations.  It adds:

* :class:`NPIMFeatureExtractor` -- a frozen ViT-B/8 pass that captures BOTH
  ``Z`` (pre-attention patch embeddings at the input of ``blocks[0]``) and
  ``Y`` (block-8 patch tokens used by the CADIC/P1 readout).  The extractor
  refuses to load unless the checkpoint SHA-256 matches the caller's pin and
  the architecture satisfies the patch-independence preconditions.
* Context/key construction from ``Z`` ONLY.  ``Y`` never enters the predictor
  input, and the target patch's own ``Z[p]`` is never included in ``key_p``.

Mathematical contract (handoff sections 3.2 and 8.1)
----------------------------------------------------
For target patch ``p`` on the 28x28 grid::

    zbar_N,p   = mean_{q in N4(p)} Z[q]                 (no padding copy of p)
    zbar_G,!p  = sum_{q != p} Z[q] / 783
    u_p        = 0.5 * zbar_N,p + 0.5 * zbar_G,!p + gamma * e(p)
    k_p        = normalize(P u_p, eps)                  P in R^{64x768}

``gamma`` defaults to ``0.0`` for EXP-NPIM-00 (coordinate-only ablation is a
separate, later experiment).  The global leave-one-out mean is computed with
prefix/suffix cumulative sums that never contain ``Z[p]``; the FP32
``sum(Z) - Z[p]`` shortcut is *not* used.
```

### `models/hope_cad/npim_proximal.py`

```text
Rank-compressed, image-clock proximal associative predictors for NPIM-CAD.

This is a NEW, isolated EXP-NPIM-00 module.  It does not reuse the MLP
objective of :mod:`models.hope_cad.continuum_memory`; it implements the
closed-form ridge proximal update of handoff section 4.

For a level with persistent weight ``W0`` and a chunk of ``n`` patch pairs
``(k_i, y_i)`` observed since that level's last commit::

    A = K K^T / n,   B = V K^T / n
    F(W) = ||W K - V||_F^2 / (2n) + (lambda/2) ||W - W0||_F^2
    W_new = (B + lambda W0) (A + lambda I_r)^{-1}

The solve uses Cholesky (never an explicit inverse) and only sufficient
statistics ``S_kk = sum k k^T``, ``S_yk = sum y k^T`` and ``N_pairs`` are
persisted between commits.
```

### `models/hope_cad/npim_state.py`

```text
Deterministic state hashing, byte accounting and atomic persistence for NPIM-CAD.

The helpers are intentionally generic over a nested ``state`` mapping whose
tensor leaves are the persistent detector state.  They extend, but do not
modify, :mod:`models.hope_cad.state`.
```

### `models/hope_cad/self_modifying_titans.py`

```text
Causal linear self-modifying memories from Nested Learning Eq. 83–93.

The residual MLP variant is deferred. Linear states use the printed Eq. 93
recurrence, including its data-dependent retention and fixed-chunk gradients.
```

### `models/hope_cad/state.py`

```text
Small, generic utilities for persistent HOPE tensor state.

This module deliberately knows nothing about Self-Modifying Titans, CMS, or
anomaly detection. It provides value-style snapshots for tests and future
online-memory modules while leaving ordinary nn.Module parameters and transient
forward tensors under their owners' control.
```

### `models/meta_nath_core.py`

```text
MetaNATHCore - Phase 1 + 2 system core for Meta-NATH CAD.

Components:
    Eyes       = Frozen vision backbone (DINOv2 now, DINOv3-ready adapter)
    Fast Memory = TTTEngine (TITANS Delta Rule)
    Gate       = ACCGating (Social Welfare)
    Slow Memory = CADICCoreset (Unified Memory Bank)

Design notes:
    - the backbone always stays in eval mode, even when model.train() is called
    - TTTEngine / ACCGating / CADICCoreset are not nn.Module instances
      and require a custom full_state_dict() for complete checkpoints
    - forward() runs Phase 1 (TTT) + Phase 2 (consolidation)
      while scoring is handled separately by score_image()
```

### `models/null_space_proj.py`

```text
NSP2 projector for Phase 3 consolidation.

The projector is intentionally small: fit a task subspace from anchor
embeddings, then project eligible gradients away from that subspace.
```

### `models/titans_memory.py`

```text
TITANS Fast Memory for Phase 1 of Meta-NATH CAD.

Design note: this is not an MLP or a trainable neural network.
The TITANS memory is a single matrix M [d x d] updated by the
Delta Rule entirely under torch.no_grad().

Math (instruction_CAD.md section 2):
    M_t = (1 - alpha) * M_{t-1} + eta_t * (v_t - M_{t-1} k_t) k_t^T
    eta_t = eta0 / (1 + surprise_t)
    clamp M to [-5.0, 5.0]
```
