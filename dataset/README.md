# dataset/

## Module notes

Original module documentation, moved here so the source files stay short.

### `dataset/anomaly_generators/__init__.py`

```text
Each generator implements the interface: AnomalyGeneratorBase
    .generate(img_np, category) -> (result_img_np, mask_np, has_anomaly: bool)

Usage in the active YAML config:
    dataset:
      anomaly_generator: "superpixel"   # or "perlin", "destseg", "realnet", "mixed"
```

### `dataset/anomaly_generators/base.py`

```text
Every subclass must implement:
    generate(img_np, category) -> (result_img_np, mask_np, has_anomaly)

img_np      : np.ndarray  shape (H, W, 3), dtype float32, range [0, 255]
category    : str         e.g. "bottle", "capsule"

result_img_np : np.ndarray  same shape as img_np, dtype float32, range [0, 255]
mask_np       : np.ndarray  shape (H, W), dtype float32, values in {0, 1}
has_anomaly   : bool        True if a real anomaly was placed
```

### `dataset/anomaly_generators/destseg.py`

```text
DeSTSegAnomalyGenerator

Reference: DeSTSeg — Segmentation-Based Deep Anomaly Detection with Self-Supervised Training (Zhang et al., CVPR 2023)

  1. Perlin noise mask (same as PerlinAnomalyGenerator)
  2. Raw DTD texture (no augmentation)
  3. Blend:  I*(1-mask) + (1-β)*DTD*mask + β*I*mask
```

### `dataset/anomaly_generators/mixed.py`

```text
Meta-generator: randomly selects one of the registered generators
each time generate() is called.

Useful for training with maximum anomaly diversity — the model sees
Superpixel, Perlin (DRAEM), DeSTSeg, and Realnet anomalies within the
same epoch.

Config keys:
    mixed_generators : list of generator names + optional weights
                       (default: all four equally weighted)
    e.g.
        mixed_generators:
          - [superpixel, 1]
          - [perlin,     2]
          - [destseg,    1]
          - [realnet,    2]

    All other generator-specific keys (dtd_dir, perlin_scale, ...) are
    passed through to the sub-generators as usual.
```

### `dataset/anomaly_generators/perlin.py`

```text
Reference: DRAEM — Discriminatively trained Reconstruction Embedding for Surface Anomaly Detection (Zavrtanik et al., ICCV 2021)

  1. Generate 2-D Perlin noise (multi-scale, random resolution)
  2. Rotate the noise map randomly (−90° → +90°)
  3. Threshold at 0.5 → binary mask
  4. Pick DTD texture → augment with 3 random colour transforms
  5. Blend:  I*(1-mask) + (1-β)*DTD*mask + β*I*mask
```

### `dataset/anomaly_generators/realnet.py`

```text
Reference: RealNet — A Feature Selection Network with Realistic Synthetic Anomaly for Anomaly Detection (Zhang et al., CVPR 2024)

  1. Perlin noise mask × foreground mask  → final mask   (both-aware)
  2. Probabilistic source choice:
       • 'dtd'  (p = dtd_weight)   → DTD texture + 3 colour augments
       • 'sdas' (p = 1-dtd_weight) → SDAS images (class-specific generated anomalies, or replay-buffer images)
  3. Blend:
       factor * (mask * src) + (1-factor) * (mask * img) + (1-mask) * img
```

### `dataset/anomaly_generators/superpixel.py`

```text
Nested Learning's own method

  1. Foreground mask      — Otsu thresholding, category-aware
  2. Semantic mask        — SLIC superpixel selection + area filter (0.5%–15%)
  3. Anomaly source       — DTD texture (augmented) OR self-shift + luminance jitter
  4. Alpha blend          — factor * (mask * src) + (1-factor) * (mask * img)
```

### `dataset/validate_mvtec.py`

```text
Read-only validation of the local MVTec AD tree (data/mvtec), no re-download.

Mirrors what the current pipeline consumes:

  1. Tree layout required by dataset/download_mvtec.py
     (15 canonical categories x {train/good, test, ground_truth}), plus the
     test/mask pairing required by dataset/benchmark_protocol_v1.py at eval time
     (every defective test PNG has ground_truth/<defect>/<stem>_mask.png).
  2. No symlinks anywhere in the tree.
  3. train/good filename listings of all 15 categories reproduce the digest
     recorded by scripts/hope_cad/rebuild_frozen_features_v1.py
     (results/hope_cad/frozen_features_v1/source_manifest.json).
  4. Byte-level SHA-256 + size of the train/good images consumed by the current
     R1/P0/P1 runs match that same manifest.

Exit code: 0 = PASS, 1 = FAIL. No arguments, no network access.
```
