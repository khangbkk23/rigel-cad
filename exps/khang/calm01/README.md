# exps/khang/calm01/

## Module notes

Original module documentation, moved here so the source files stay short.

### `exps/khang/calm01/calm.py`

```text
CALM-01: Capacity-Anchored Layered Memory, retention-only (no certificate, raw-NN scoring).

Fast level (event clock, one call per arriving normal image of the current category ``c``):
greedy exact-swap descent on

    L(S) = sum_k w_k K_k(S) + w_c sum_{z in Z} d_c(z, S),     w_k = p_k / (s_k N_k)

where row ``j`` carries observed normal mass ``mu_j`` and transport cost ``kappa_j``; ``K_k`` is the
sum of ``kappa`` over rows owned by ``k``; ``N_k`` the category's observed mass (current image
included for ``c``); ``d_c`` the distance to the nearest row owned by ``c``. Evicting ``j`` moves
``(mu_j, kappa_j)`` to its nearest remaining same-category row ``j'`` and adds ``mu_j d(m_j, m_j')``.

Slow level (boundary clock): ``p_k <- clip(p_k exp(eta (Delta_k - mean Delta)), 1/4, 4)``, mean 1,
with ``Delta_k = J_k - J_k^acq`` and ``J_k = K_k / (N_k s_k)``. A multiplicative-weights feedback
heuristic toward ``min max_k Delta_k``; no convergence or KKT guarantee is claimed.
```
