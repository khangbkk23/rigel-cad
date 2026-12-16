# exps/khang/rigel_rep01/

## Module notes

Original module documentation, moved here so the source files stay short.

### `exps/khang/rigel_rep01/r1.py`

```text
RIGEL-REP-01 representation R1 (SPEC.md §2): one frozen DINOv2-reg ViT-B/14 pass, two block groups.

    g_early   = mean of raw outputs of blocks (2, 3, 4, 5)   (0-based; Dinomaly group 1)
    g_current = mean of raw outputs of blocks (6, 7, 8, 9)   (0-based; canonical RIGEL-CAD token, Dinomaly group 2)
    prefix (CLS + 4 registers) removed from both, then
    z_R1 = unit(0.5 * unit(g_current) + 0.5 * unit(g_early))  (fp32)  -> fp16

The canonical branch unit(g_current).half() is returned too (parity check C1 only). Same weights, input and
preprocessing as rigel_cad.encoders.RigelDinoEncoder; no parameter is added.
```

### `exps/khang/rigel_rep01/run.py`

```text
RIGEL-REP-01 driver (SPEC.md). Stages:

python -B -m exps.khang.rigel_rep01.run extract                 # GPU: R1 tokens of MVTec / VisA / MPDD (train + test)
python -B -m exps.khang.rigel_rep01.run audit                   # Phase 1 correctness C1-C6 (+ encoder timing)
python -B -m exps.khang.rigel_rep01.run cell <ds> <o> <seed>    # GPU: 6 arms, fits, grids, bytes, runtime, C7 parity
python -B -m exps.khang.rigel_rep01.run metrics <ds> <o> <seed> # CPU: per-stage Pixel AP / Image AUROC (+ bootstrap, o=a)
python -B -m exps.khang.rigel_rep01.run gate2 | gate3           # registered gates (SPEC §7)
python -B -m exps.khang.rigel_rep01.run long <a|b|c>            # GPU: Task C 27-task stream (canonical, 4 arms)
python -B -m exps.khang.rigel_rep01.run long_metrics <a|b|c>    # CPU: Task C metrics and summaries
python -B -m exps.khang.rigel_rep01.run diag                    # normal-only diagnostics (descriptive)
```
