# scripts/hope_cad/

## Module notes

Original module documentation, moved here so the source files stay short.

### `scripts/hope_cad/provision_vit_b8_checkpoint.py`

```text
Provision and verify the CADIC-compatible ViT-B/8 AugReg ImageNet-21K checkpoint.

The historical local artifact
``checkpoints/cadic/vit_base_patch8_224_augreg_in21k_state_dict.pth``
is not recoverable.  This script rebuilds an auditable, explicitly versioned
replacement from the pinned public source

    https://huggingface.co/timm/vit_base_patch8_224.augreg_in21k
    revision 3c68ba3fef589ef43b862ec19254ecb1146506c3

and never modifies pretrained tensor values.  Both upstream serializations are
downloaded and cross-checked bitwise before a flat state dict compatible with
``timm.create_model("vit_base_patch8_224", pretrained=False, num_classes=0)``
is written for the existing :mod:`models.feature_extractors.cadic_vit_v1`
adapter (which loads with ``strict=True``).

This module is additive: it does not touch any existing scientific core file.
```

### `scripts/hope_cad/rebuild_frozen_features_v1.py`

```text
Rebuild canonical clean and RGB-masked ViT-B/8 feature caches for all 15 MVTec AD classes.

Scope of this tool (one-time, reusable feature preparation):

* source images: ``data/mvtec/<category>/train/good/*.png`` only, canonical
  protocol order from ``conf/benchmarks/protocols/mvtec_1x15_v1.yaml``;
* representation: the frozen CADIC-compatible ViT-B/8 extractor in
  :mod:`models.feature_extractors.cadic_vit_v1` (block 8 capture, CLS removed,
  FP32, no post-hoc normalization);
* two views per source image: ``clean`` and ``masked_rgb16`` where the shared
  16-region RGB mask of ``exps.khang.ol04.hope_outer_learning_pilot_v1.mask_rgb`` is
  applied to the *normalized input image* before ViT attention;
* outputs: ``results/hope_cad/frozen_features_v1/{clean,masked_rgb16}/<category>_train.pt``
  with per-image integrity records, atomic writes and completion markers.

No training, no feature statistics, no dimensionality reduction, no precision
change and no evaluation data are involved.  This module is additive and does
not modify any existing scientific core file.
```
