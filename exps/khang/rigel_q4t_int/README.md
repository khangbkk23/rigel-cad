# exps/khang/rigel_q4t_int/

## Module notes

Original module documentation, moved here so the source files stay short.

### `exps/khang/rigel_q4t_int/verify.py`

```text
RIGEL-Q4T-INT: verification of the official rigel_cad 'int4_triangular' storage backend against the research Q4T
implementation (exps/khang/rigel_q8/d1.py ArmQ4, run through exps/khang/rigel_cc01/cc.Stream) and of the default fp16 backend
against the locked RIGEL-CAD v1 benchmark. Integration check only: no new method, hyperparameter or result search.

    python -B -m exps.khang.rigel_q4t_int.verify stream <ds>      # GPU: mvtec | visa | mpdd, order a, seed 2711
    python -B -m exps.khang.rigel_q4t_int.verify summary

Per dataset (canonical K: token caches, read-only; nothing is written to existing caches or result files):
  * the package fits each task itself (RigelCAD.fit_task) for both backends; its per-task coreset keys, S_t and n_t are
    compared with the cached v1 fits that the research Q4T run used;
  * the research ArmQ4 is fed the cached fits; after every task the package int4 codes, fp16 scales, task order of the
    survivors (implicitly, via bitwise codes), fp32 triangle, count and whitener are compared bitwise;
  * every stage's grid is compared bitwise with the cached research Q4T grids (RIGEL-CC-01) and, for the fp16 backend,
    with the locked v1 grids (arm E of NL03-MULTIRATE-01);
  * metrics per stage (rigel_cad.metrics) are compared with the locked RIGEL-CC-01 METRICS (Q4T) and the locked v1
    METRICS (E); stream summaries (final AP / AUROC / forgetting / acquisition / prequential) are reported;
  * the final package checkpoint is compared tensor by tensor with the research Q4T persisted state;
  * save -> load -> continue (MVTec: after task 7 of 15, so consolidation binds after restoration; MPDD: after task 3);
  * accounting (logical, tensor payload, file size, resident and peak GPU memory) and update / scoring time.
```
