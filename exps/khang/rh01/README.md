# exps/khang/rh01/

## Module notes

Original module documentation, moved here so the source files stay short.

### `exps/khang/rh01/numerics.py`

```text
RH-01 numerics-repair preflight (user option b). No development data, no labels.

Hypothesis: under BF16 autocast, phi(q) = elu(q) + 1 rounds to exactly 0 once q < ~-5.5 (BF16 spacing near 1 is
2^-7; FP32 needs q < ~-16.6). If a token's phi(q) vanishes in every channel of a head, the normalizer
phi(q).sum_s phi(k) is 0, z = 1/0 = inf and the output is 0 * inf = NaN.

Fix candidate (applied identically to every arm): the LinearAttention2 core (elu features, kv, normalizer, output
einsum) runs in FP32 with autocast disabled, exactly the official FP32 arithmetic; qkv/proj stay under autocast.
In FP32 evaluation the patched forward is the original forward, op for op.

  python -m exps.khang.rh01.numerics probe    # zero-feature / zero-denominator rates on existing states (BF16 vs FP32)
  python -m exps.khang.rh01.numerics parity   # FP32 identity, BF16 error vs FP32 reference, step time
  python -m exps.khang.rh01.numerics stress   # 1,000-step continuation from J15 2711 at the failure-region LR
```
