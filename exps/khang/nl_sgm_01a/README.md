# exps/khang/nl_sgm_01a/

## Module notes

Original module documentation, moved here so the source files stay short.

### `exps/khang/nl_sgm_01a/am02.py`

```text
NL-SGM-01A-AM02 — minimal historical-support retention experiment: arm definitions (no outcome code here).

Four conceptual controls at the B1 persistent budget (7,680,000 B), all category-balanced
(AD-02 per_group_quota over the categories seen so far, remainder to earlier tasks):

  C1  FPS_FP32      boundary FPS (canonical csg01.select_fps via rules.FPSRule), FP32 rows + 1 B owner -> 2,499 rows
  C2  FPS_PQ        the same FPSRule run on PQ-decoded rows, fixed FP16 codebook C0 fit at the end of task 0
                    (rules.CodecArm kind 'pq_fixed'), 96 B code + 1 B owner -> 75,121 rows
  C3  HASH_PQ       same quotas and codec as C2, within-category bottom-q by fixed hash priority (QuotaHashRule)
  C4  SAMEID_PQ     C1's row identities at every boundary, stored as C0 codes (offline; 2,499 rows, < B1 bytes)

C1-C3 are causal stream arms. C4 is a same-identity diagnostic: it reads FP32 rows only at their write time
(C0 is frozen, so encoding at write time == encoding later) and never selects anything.
```

### `exps/khang/nl_sgm_01a/am02_run.py`

```text
NL-SGM-01A-AM02/v2 runner. One stage per process (per-arm peak RSS and wall are then exact).

    python -m exps.khang.nl_sgm_01a.am02_run lock            # create-exclusive LOCK.json (no outcome)
    python -m exps.khang.nl_sgm_01a.am02_run a0              # frozen references W_c + per-category oracle minima
    python -m exps.khang.nl_sgm_01a.am02_run arm C1_FPS_FP32 | C3_HASH_PQ | C2_FPS_PQ
    python -m exps.khang.nl_sgm_01a.am02_run c4              # same-identity PQ from C1 checkpoints + codec diagnostics

Every stage: verifies LOCK, enforces caps (wall per stage, peak RSS, disk), writes boundary checkpoints and
per-boundary outputs (partial outputs survive a stop), and raises on any integrity/exactness failure.
Only EVAL probes are scored against arms; SEL probes are scored only against W_c (scales).
```

### `exps/khang/nl_sgm_01a/exact.py`

```text
Certified exact 1-NN for SC-SN-01 (R1).

Reference distance (the SC-SN-01 per-pair value used by *every* arm, oracle and diagnostic):

    D(q, r) = sqrt( sum_i (float64(q_i) - float64(r_i))^2 )      direct-difference FP64, no cancellation

1-NN = min_r D(q, r); ties -> lowest global row index.

Screen (FP32 GEMM) and completeness argument
--------------------------------------------
For a query q and rows r the screen computes ``t(r) = fl32(||r||^2) - 2 fl32(q . r)`` (the per-query constant
||q||^2 is dropped). With the inputs exactly representable in FP32 and the BLAS inner product evaluated with FP32
multiplications / additions / FMAs in any order (Higham, Thm 3.1 / 3.5: |fl(q.r) - q.r| <= gamma_n sum |q_i r_i|
<= gamma_n ||q|| ||r||, gamma_n = n u / (1 - n u), u = 2^-24, n = 768) and the two FP32 roundings of the final
subtraction, ``|t(r) - t_true(r)| <= E_q``  with

    E_q = 2 gamma_n ||q|| R + u (R^2 + 2 ||q|| R) + u R^2 + u (R^2 + 2||q||R),   R = max_r ||r|| in the row set.

The true squared distance is ||q||^2 + t_true(r). Let r* be any row with minimal *reference* value D. D^2 differs
from the true squared distance by at most eps64 = gamma_n(2^-53) * D^2_true (+ the sqrt rounding, monotone).
Hence every row that can attain min D satisfies ``t(r) <= min_r' t(r') + 2 E_q + 2 eps_q`` with
eps_q = 4 gamma_n(2^-53) (||q|| + R)^2 (an upper bound of eps64 for every row). All rows passing this band are
re-evaluated with D and the minimum (lowest index on ties) is returned. The band is a superset of the minimisers,
so the result equals min over *all* rows of D. Assumption: the BLAS uses ordinary FP32 arithmetic (no Strassen,
no reduced precision); ``verify_screen_bound`` checks the measured screen error against E_q on every call in
tests and on BM1 data.
```

### `exps/khang/nl_sgm_01a/rules.py`

```text
NL-SGM-01A arm adapters: thin wrappers around the canonical selection rules, plus Stage-B codec wrappers.

Canonical rules re-used unchanged (imported, never copied):
  CADIC closest-pair / equal quota  -> exps.khang.calm01.closest_pair.ClosestPairMemory (p0 FP64 kernel)
  stream greedy                     -> exps.khang.task_p.p0_normal_support.Support("STREAM_GREEDY")
  AD-02 S4 / R4 partitions          -> exps.khang.ad02.hope_cad_ad02_partition (assignment, per_group_quota) with one
                                       ClosestPairMemory(cadic) per group (new implementation of the AD-02
                                       semantics; per-group parity with the canonical AD-02 memory is tested)
  boundary FPS                      -> exps.khang.csg01.select.select_fps
  CALM-L1                           -> exps.khang.calm01.arms.build("L1_FIXED_U8")
  hash-random priority              -> exps.khang.csg01.select.random_priorities
  UINT8 codec                       -> exps.khang.calm01.storage.quantize_rows (= exps.khang.csg01.quantize rule)

Every rule selects on the *decoded* rows it stores. Provenance (global writer id) is never read by a rule's
decision except as the opaque serial the canonical classes already carry; owners are read only by rules that
need them (quota, partition bookkeeping, FPS per-category quotas, CALM, B7 codebook version).
```
