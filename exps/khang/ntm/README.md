# exps/khang/ntm/

## Module notes

Original module documentation, moved here so the source files stay short.

### `exps/khang/ntm/stage0.py`

```text
NTM-00 Stage 0: exploratory screen of the Nested Test-time Memory on the consumed P1 cohort.

Arms (patch scores; image score = max; maps = frozen P1 readout):
    BANK       d_M(z)                                  continual CALM-L1 bank (slow level)
    CTX        d_X(z)                                  in-image context memory (fast level)
    NTM_FLOOR  min(d_M, max(d_X, tau_{owner(NN_M)}))   nested, primary
    NTM_MIN    min(d_M, d_X)                           nested, no floor

    prepare   label-free: tau (training data only), d_M + owners (parity with CALM-02A), d_X
    lock      create-exclusive LOCK.json
    evaluate  the single mask read; GO / NO-GO by the pre-registered rule
    audit     sklearn recomputation; BANK must reproduce CALM-02A's CALM-L1 numbers
```
