# NL-SGM-00 — Headroom decomposition plan (plan only; nothing here was measured)

Scorer: SC-SN-01 (`SCORER_CONTRACTS.json`). Data: lawful writers and frozen normal probes (`DATA_CUSTODY.json`).
Notation: `z` probe patch of category `c`; `k` boundary index (end of task k); `a(c)` acquisition boundary of c;
`W_k` all writer patches up to k (offline oracle A0); `S_k^X` decoded bank of arm X at k; `d(z, S) = min_m ||z − m||`.

## Channel definitions and estimators

| channel | quantity | estimator (per probe patch, then image/category/macro) | arms |
|---|---|---|---|
| **H1 selection** | `E_sel = d(z, S^X_sel) − d(z, W_k) ≥ 0` (lossless subset) | exact; report mean, p95, max, relative to `d(z, W_k)`; image-max Spearman and top-1%/5% patch precision vs A0; NN identity recall = 1[argmin under X = argmin under A0] | A2–A8 vs A0 |
| **H2 compression** | `E_q = d(z, Q(S^X)) − d(z, S^X)`, identical identities | signed and absolute; compare to per-row bound `δ = max ||x − Q(x)||` | B2, B3 vs B1 |
| **H1×H2 trade at matched bytes** | `E_tot = d(z, S^{X,codec}_{B}) − d(z, W_k)` | the decisive Stage-B quantity: does a cheaper codec at equal bytes lower total excess? | B1, B4, B5, B7, B8 |
| **H3 consolidation drift** | for every stored row j, `drift_j(k) = ||dec_k(code_j) − dec_{s(j)}(code_j)||`, where `s(j)` is the boundary at which j was written; probe-level `E_drift = d(z, S_k) − d(z, S_k^{frozen-at-a(c)})` restricted to rows of old categories | exact; per old category; tracks how much a codebook update moves old decoded support with no index change | B6 vs B5 (and B7 = 0 by construction) |
| **H4 cross-category masking** | `G_mask(z,k) = d(z, W_k^{(c)}) − d(z, W_k) ≥ 0` and owner-switch rate `1[owner(argmin) ≠ c]` | offline category-oracle A1 vs A0; also per arm with owner metadata (diagnostic only) | A0, A1; every arm (owner diagnostic) |
| cross-task normal drift | `Δ_c(k) = median_z [d(z, S_k) − d(z, S_{a(c)})]` | per old category, acquisition → each later boundary | all arms |

Additive identity used for attribution (exact for every probe patch):
`d(z, S_k^{arm}) − d(z, W_k^{(c)}) = [d(z,S^X_sel) − d(z,W_k)]_{H1} + [d(z,Q_k S^X) − d(z,S^X)]_{H2+H3} − G_mask(z,k)_{H4}`,
with H2 and H3 separated by evaluating the same codes under the acquisition-time and current codebooks.
H4 enters with a negative sign on normal probes: masking *lowers* normal scores (benign for normals) and can
lower anomaly scores (harmful) — 01A can only bound its normal-side magnitude; its anomaly-side effect needs
the later, separately preregistered anomaly evaluation.

## Coverage and safety diagnostics
- **Rare-mode coverage.** Per category, writer patches whose 16-NN radius inside the category's full writer pool is in
  the top 10% are "rare modes" (oracle-defined, offline). Coverage = fraction of rare-mode patches within the
  category-median full-pool NN distance of some decoded row. Report per category and worst category.
- **Spatial coverage.** 7×7 occupancy histogram of the source positions of stored rows (bins of 4×4 patches); entropy,
  min-bin count, and per-category evenness (AD-02 mediator).
- **False support.** For each decoded row m: `f(m) = d(m, W_k) / q50_c` where `q50_c` is the category median real-to-real
  NN distance. Flag `f > 1`. Gap probes: midpoints of random real patch pairs from different categories and from
  different modes of one category; report acceptance (score below the probe-normal p95) relative to the uncompressed
  control. A codec/consolidation that accepts gaps more often than B1 fails the safety screen.
- **Collapse.** For any transform: singular values, mean pairwise distance ratio vs identity features, and distortion
  measured only against the frozen identity-metric teacher (never against a learned teacher).

## Decision logic for 01A (normal-only screens; preregister before any arm runs)
1. **Scorer feasibility (Stage A).** The best conventional B1 arm must have finite, reproducible distortions, CPU/GPU
   parity, and per-image latency within budget. Report H1 per category.
2. **Compression headroom (Stage B).** PASS iff, at B1 bytes, the best PQ arm (B5/B6/B7) reduces macro mean `E_tot`
   by ≥ 25% versus the better of B1/B4, its CI excludes 0 (category-stratified whole-image bootstrap), no category worsens
   by > 10%, and the false-support and rare-mode screens are not worse than B1.
3. **Consolidation problem exists (Stage B, NL precondition).** PASS iff (a) fixed-codebook B5 has late-category excess
   ≥ 15% above refit B6, (b) B6 causes measurable old-category drift (`E_drift` p95 > the B5 quantisation p95), and
   (c) append-only B7 does not match B6 on both late-category excess and old drift at B1.
4. Stage C may be proposed only if 2 and 3 both PASS. If 2 fails → `NO_COMPRESSION_HEADROOM`; if 2 passes and 3 fails →
   `CONVENTIONAL_PQ_SUFFICIENT` (NSGC's NL claim has nothing to fix). Thresholds are the defaults proposed here; the owner
   may change them only before the 01A lock.
5. **H4 report.** If macro `G_mask` on old categories at the final boundary exceeds macro `E_sel` of the best arm, record
   `H4_DOMINANT`: support consolidation cannot address the main channel, which bears on whether Stage C is worth running.
