# exps/khang/rigel_eng_01/

## Module notes

Original module documentation, moved here so the source files stay short.

### `exps/khang/rigel_eng_01/check.py`

```text
RIGEL-ENG-01: bitwise check of the rigel_cad 1.1.1 engineering changes on the real streams (no new method).

    python -B -m exps.khang.rigel_eng_01.check <ds>        # GPU: mvtec | visa | mpdd (order a, seed 2711)
    python -B -m exps.khang.rigel_eng_01.check summary

Per dataset (canonical K: token caches, read-only; nothing existing is overwritten):
  * every task's package fit (RigelCAD.compute_fit, CUDA-graph k-centre) == the cached v1 fit (coreset keys, S_t, n_t)
    that produced the locked results; fit time new vs the plain-loop k-centre (greedy_kcenter_reference) on the same
    tokens;
  * the fits written into fp16 @ 8 MiB and int4_triangular @ 8 MiB models (write_task): number of keys per stage ==
    RIGEL-Q4T-INT, final state == the saved 1.1 checkpoints (bench E state, Q4T integration state), tensor by tensor;
  * scoring: last category, every stage, grid with the state == grid with RigelCAD.prepare(state) == locked grid
    (v1: NL03-MULTIRATE-01 arm E; Q4T: RIGEL-CC-01);
  * batch-1 head latency of the final state: RigelState path (keys moved and multiplied per call) vs Prepared.
```
