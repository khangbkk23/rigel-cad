# exps/khang/g3e_paper_01/

## Module notes

Original module documentation, moved here so the source files stay short.

### `exps/khang/g3e_paper_01/learner.py`

```text
G3E-PAPER-01 stream learner: the proposed method G3-E and its references/ablations over full-train task tokens.

U and E reproduce exps.khang.nl03_multirate_01.final.Learner exactly (same g3.fit_task call, same PC.kc_select call through
CO._Ids, same B.whiten, same byte accounting); the other arms reuse the NL03-PRESSURE-00 rules on the same per-task
canonical material:

    U        canonical G3, unbounded union of per-task 1 % coresets, pooled S            bytes n*1536 + S_B
    E@<MiB>  G3-E: task-boundary greedy k-centre (kc_select) of K u C_t to cap (B - S_B)/1536, pooled S
    E@inf    E with no budget (must equal U bitwise)
    Q        hindsight k-centre over the union of all seen coresets to E's cap, pooled S
    E4       E's keys, W from the current task's S_t only                               bytes as E
    F        Euclidean (W = I), E rule at cap B/1536 (all bytes as keys)
    G        generic covariance W (canonical G1b: centred FIT feature covariance, shrink 0.5), E rule at (B - G1_B)/1536
    FIFO     oldest keys evicted first (PC.fifo_select) at E's cap, pooled S
    B1       E's keys, no whitening (W = I)                                             bytes n*1536 (E's keys only)
```

### `exps/khang/g3e_paper_01/vitb8.py`

```text
G3E-PAPER-01 PART B: matched-backbone (CADIC) token contract and one-time feature extraction to K:.

CONTRACT (documented before running; MATCHED_BACKBONE_ABLATION):
- Backbone: timm `vit_base_patch8_224`, ImageNet-21k weights (augreg in21k), frozen; local checkpoint
  checkpoints/cadic/vit_base_patch8_224_augreg_in21k_state_dict.pth, sha256 755e9f5f…a415 (343,282,995 B), already
  on disk (no download); loaded strictly by the repository's CADIC adapter models/feature_extractors/cadic_vit_v1.py.
- Layer: output of transformer block 9 (one-based; blocks[8]), the CADIC paper's choice (layer 9 of 12), before the
  final norm; CLS removed -> 784 = 28 x 28 patch tokens x 768.
- Front end: PIL RGB, direct square bilinear resize to 224 x 224 (full field of view, same geometry as the canonical
  DINOv2 392 front end, so the 28 x 28 grid and the A1 readout are unchanged), ToTensor, ImageNet mean/std
  (0.485, 0.456, 0.406)/(0.229, 0.224, 0.225) = the repository's existing CADIC contract (timm's augreg default would be
  0.5/0.5; recorded as a known ambiguity, not tuned).
- Token contract for G3: per-token L2 normalisation (A.unit), stored fp16 [n_img, 784, 768], exactly as the DINOv2
  caches are consumed by G3. Train rows: sorted relative_path (= final.train_rows_sorted); test rows: the canonical
  test row order (G.test_rows), checked against the DINOv2 benchmark grids' row order.
```
