# exps/khang/rigel_q8/

## Module notes

Original module documentation, moved here so the source files stay short.

### `exps/khang/rigel_q8/q8.py`

```text
RIGEL-Q8-01 method code (registered in exps/khang/rigel_q8/PREREG.md): int8 keys and a triangular slow statistic, so the
same 8 MiB holds more keys. Only storage changes; the write rule (1 % per-task k-centre coreset, v1 consolidation)
and the read-out (whitened nearest-key energy) are the v1 primitives of rigel_cad.ops.

Arms (shared per-task fit C_t, S_t, n_t from exps.khang.rigel_gg01.gg.fit_task):
    V1   fp16 keys, cap 3,925, S v1 convention      T16  fp16 keys, cap 4,692, S fp32 triangle
    Q8   int8 keys, cap 7,830, S v1 convention      Q8T  int8 keys, cap 9,360, S fp32 triangle   (candidate)
    F    fp16 keys, cap 5,461, Euclidean            F8   int8 keys, cap 10,894, Euclidean
    U    fp16 keys, unbounded, S v1 convention
```
