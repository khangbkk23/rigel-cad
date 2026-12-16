# exps/khang/rigel_nl01/test_sc.py
"""Synthetic invariants of the RIGEL-NL-01 candidate (CPU, no data).

python -m pytest -q exps/khang/rigel_nl01/test_sc.py
"""

import torch

from exps.khang.rigel_nl01.sc import SCRigelCAD, state_residual_moment
from rigel_cad import RigelCAD, RigelConfig, ops


def _tokens(n, seed):
    g = torch.Generator().manual_seed(seed)
    base = torch.randn(8, 768, generator=g)
    x = base[torch.randint(8, (n,), generator=g)] + 0.3 * torch.randn(n, 768, generator=g)
    return ops.unit(x).half()


def test_first_task_unbinding_fp16_equals_shipped_moment():
    """Task 1, fp16, capacity not binding: M_1 = C_1, so the SC residuals of non-key tokens are the shipped residuals
    and key tokens contribute exact zeros. S equal up to fp32 summation order; n differs by the key count."""
    x = _tokens(3000, 0)
    cfg = RigelConfig(budget_mib=8, storage='fp16', device='cpu', seed=1)
    fit = RigelCAD(cfg).compute_fit(x)
    m = SCRigelCAD(cfg)
    m.write_task_sc(fit, x)
    assert torch.equal(m.fast.keys, fit.keys16)
    assert m.slow.n == fit.n + len(fit.keys16)
    assert float((m.slow.S - fit.S).norm() / fit.S.norm()) < 1e-6  # fp32 summation order only


def test_fast_level_and_bytes_unchanged():
    cfg = RigelConfig(budget_mib=1.2, storage='int4_triangular', device='cpu', seed=3)  # capacity 199 keys
    a, b = RigelCAD(cfg), SCRigelCAD(cfg)
    for k in range(4):
        x = _tokens(12000, 10 + k)
        fit = RigelCAD(cfg).compute_fit(x)
        a.write_task(fit)
        b.write_task_sc(fit, x)
        assert torch.equal(a.fast.q, b.fast.q) and torch.equal(a.fast.scale, b.fast.scale)
        assert a.persistent_bytes() == b.persistent_bytes() <= cfg.budget_bytes
    assert len(a.fast) == cfg.key_capacity  # consolidation bound during the test


def test_moment_is_residual_to_stored_keys():
    x = _tokens(500, 7).float()
    K = _tokens(40, 8).float()
    S, n = state_residual_moment(x.half(), K)
    xr = x.half().float()
    r = xr - K[ops.sqdist(xr, K).argmin(1)]
    assert n == 500 and torch.allclose(S, (r.T @ r).double(), rtol=1e-5, atol=1e-8)


def test_save_load_roundtrip_keeps_format():
    cfg = RigelConfig(budget_mib=2, storage='int4_triangular', device='cpu', seed=3)
    m = SCRigelCAD(cfg)
    x = _tokens(6000, 4)
    m.write_task_sc(RigelCAD(cfg).compute_fit(x), x)
    import os
    import tempfile

    with tempfile.TemporaryDirectory() as d:
        p = m.save(os.path.join(d, 's.rigel'))
        r = SCRigelCAD.load(p, device='cpu')
    assert torch.equal(r.slow.S_tri, m.slow.S_tri) and r.slow.n == m.slow.n
    assert torch.equal(r.fast.q, m.fast.q)
