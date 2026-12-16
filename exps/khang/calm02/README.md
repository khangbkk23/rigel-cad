# exps/khang/calm02/

## Module notes

Original module documentation, moved here so the source files stay short.

### `exps/khang/calm02/run.py`

```text
CALM-02 staged runner. Irreversibility is pushed last.

freeze   create-exclusive FREEZE_<bench>.json: source/config hashes before any training
train    label-free: stream one arm x budget; save the charged state after each task
score    label-free: score every checkpoint on the test images of the tasks learned so far
lock     create-exclusive LOCK_<bench>.json over sources (= FREEZE), features, states and scores
evaluate the single mask/label pass (create-exclusive EVAL_<bench>.json):
         primary   final native pixel AP and native forgetting AP[j,j] - AP[T,j], L2 vs L1 with
                   a paired image bootstrap;
         secondary 224^2 CADIC-definition P-AUPR / I-AUROC matrices, best-previous FM, and the
                   unmatched comparison with CADIC's reported numbers.
```
