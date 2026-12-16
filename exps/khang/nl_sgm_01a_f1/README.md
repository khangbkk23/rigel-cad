# exps/khang/nl_sgm_01a_f1/

## Module notes

Original module documentation, moved here so the source files stay short.

### `exps/khang/nl_sgm_01a_f1/f2.py`

```text
NL-SGM-01A-F2-DOM: in-domain, support-disjoint, per-category PQ codebook control (same-ID as C1/C4).

Owner-authorized 2026-11-11 after F1 (protocols/reports/task_nl_sgm_01a_f1_codec_forensic.md). One control, CPU only.
Single change vs C4: category c's acquisition support rows (C1 identities) are encoded with a codebook fit on c's OWN
writer rows EXCLUDING every gid of c's C1 acquisition support (superset of all later C1 supports of c). Recipe = C0:
M=96, K=256, FP16, k-means++ seed 20261106 (+ subspace), 25 Lloyd iterations, hash-first <= 100k rows
(exps.khang.csg01.select.random_priorities, lexsort by (priority, gid)). Scored with the AM03 path (exact.nn FP64, AM03
native_maps, image = max, exact native AP, sklearn AUROC). No test data in fitting; masks only for evaluation.

  PYTHONPATH=. CUDA_VISIBLE_DEVICES= python -m exps.khang.nl_sgm_01a_f1.f2 lock     # rule + exclusion lists, before any fit
  PYTHONPATH=. CUDA_VISIBLE_DEVICES= python -m exps.khang.nl_sgm_01a_f1.f2 run      # 15 fits + 15 x {C1, F2} scoring
  PYTHONPATH=. CUDA_VISIBLE_DEVICES= python -m exps.khang.nl_sgm_01a_f1.f2 decide   # mechanical verdict
```
