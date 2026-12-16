# exps/khang/nar_b14_01/

## Module notes

Original module documentation, moved here so the source files stay short.

### `exps/khang/nar_b14_01/run.py`

```text
NAR-B14-01: the current best NAR configuration (warm-start + mean patchwise cosine, NAR-PATCH-01) with the
front end swapped from ViT-B/8 (224, block 9) to DINOv2-reg ViT-B/14 (392 full-view resize, mean of blocks 6-9,
patch tokens only, 28x28 = 784 tokens x 768). Everything downstream is unchanged: frozen random BASE, rank 8 / 34
sites, seed 2711, alphabetical 15 tasks, FIT/CREDIT/EVAL identities, 300 fast / 30 CREDIT, lambda 0, no Reptile,
canonical task-free 15-expert minimum scorer, native Pixel AP and grid-max Image AUROC.

    python -B -m exps.khang.nar_b14_01.run extract-train      # normal train/good only (before the lock)
    python -B -m exps.khang.nar_b14_01.run lock
    python -B -m exps.khang.nar_b14_01.run execute --owner-authorized

Test features are extracted only after all 15 checkpoints are sealed. Comparator: sealed NAR-PATCH-01 (read only).
```
