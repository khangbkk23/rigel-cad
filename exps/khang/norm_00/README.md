# exps/khang/norm_00/

## Module notes

Original module documentation, moved here so the source files stay short.

### `exps/khang/norm_00/run.py`

```text
NORM-00: single-factor normalisation control on the exact 1-NN ceiling (prepared; execution needs owner
authorisation: GPU feature extraction ~0.3 GPU-h and reads of the historically exposed MVTec test masks).

    python -m exps.khang.norm_00.run lock
    python -m exps.khang.norm_00.run evaluate

Prereg: protocols/plans/norm_00_prereg.md. Arms differ ONLY in the input normalisation:
  IMN  = the existing CALM-02 caches (ImageNet mean/std; the current project front end), read unchanged;
  INC  = the same images, same resize (full image, 224, PIL bilinear), same ViT-B/8 block 9, re-extracted with
         mean = std = (0.5, 0.5, 0.5) (the checkpoint's own configuration). Nothing is cached to disk.
Per category (single task, no continual learning): bank = all training patches of the category; scorer = exact
Euclidean 1-NN (certified, exps.khang.nl_cad_pilot_00.nnx); maps 28x28 -> native bilinear and 224 x 224; image score = map
max. Historical code and artifacts are imported read-only.
```
