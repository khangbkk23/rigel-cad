# exps/khang/csg01/

## Module notes

Original module documentation, moved here so the source files stay short.

### `exps/khang/csg01/quantize.py`

```text
Per-vector affine UINT8 quantization for CSG-01 Arm C/D.

Registered quantizer:

    xmin = min_j x_j
    xmax = max_j x_j
    step = (xmax - xmin) / 255
    q_j  = clamp(rint((x_j - xmin) / step), 0, 255)      # rint = ties-to-even
    xhat_j = xmin + step * q_j

``xmin`` and ``step`` are stored as float32 and used in decode; constant vectors
use step=0, q=0, xhat=xmin.  The decoded buffer is temporary working memory.
```

### `exps/khang/csg01/run.py`

```text
CSG-01 G2 execution: distance-preserving quantized normal-support memory.

Commands (after G0 lock and G1 tests):

    python -m exps.khang.csg01.run verify
    python -m exps.khang.csg01.run lock
    python -m exps.khang.csg01.run parity --device cuda
    python -m exps.khang.csg01.run experiment --device cpu --tag cpu
    python -m exps.khang.csg01.run experiment --device cuda --tag cuda
    python -m exps.khang.csg01.run seal

Only normal MVTec AD v1 train/good identities and the frozen normal feature
cache are read.  G3 is not executed.
```

### `exps/khang/csg01/select.py`

```text
Deterministic support selection for CSG-01.

Arm B/C: exact farthest-first selection (FPS) over the causal writer prefix,
51 descriptors per bin plus one extra in bin 0 (all bins have equal candidate
counts, so the largest-count tie-break resolves to the lowest bin index).

Arm D: deterministic hash-random selection with the same quotas.

Arm E: the same FPS policy with the byte-matched smaller quota vector.

No N x N matrix is constructed.  Each FPS step needs one matrix-vector product
against the current selected point and an O(N) min-distance update.
```
