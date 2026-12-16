# exps/khang/nsgp_f0/

## Module notes

Original module documentation, moved here so the source files stay short.

### `exps/khang/nsgp_f0/geometry_posthoc.py`

```text
NSGP-F0 secondary analysis S-e, POST HOC replacement of the locked `run.py geometry` command.

    python -m exps.khang.nsgp_f0.geometry_posthoc

Why this file exists: the locked command aborted on its own consistency check `d_H <= paired max + 1e-9` (C0_C,
bottle). The paired maximum was computed as `(x_hat - x).double().norm()`: the subtraction ran in FP32 and lost
~1.4e-8, while d_H was computed in FP64 direct difference by exact.nn. The theorem itself was not violated (max
score error 7.58 <= d_H 12.96). NSGP-F0 admits no amendment to locked sources, so this new, unlocked,
reporting-only file recomputes S-e with every difference in FP64. It reads only the locked fit states, the locked
EVAL distances and the bank; it changes no gate input and is written after the EVAL probes were read.
Mechanical failure record: results/hope_cad/nsgp_f0/MECHANICAL_FAILURES.json.
```

### `exps/khang/nsgp_f0/run.py`

```text
NSGP-F0 execution (normal-only; no MVTec test feature, label or mask is ever opened).

    python -m exps.khang.nsgp_f0.run audit        # A0: provenance + numerical reconstruction of the canonical B0 bank (pre-lock)
    python -m exps.khang.nsgp_f0.run fit T        # static compressors on the bank at boundary T (+ training-only FITQ scores)
    python -m exps.khang.nsgp_f0.run select       # preregistered N0 budget selection from training-only FITQ scores
    python -m exps.khang.nsgp_f0.run eval T       # independent probes (EVAL) + secondary cohorts at boundary T
    python -m exps.khang.nsgp_f0.run geometry     # final-boundary exact Hausdorff, paired bounds, theorem check, rarity

Every output is create-exclusive; a command resumes by skipping completed files.
```
