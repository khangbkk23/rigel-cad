# exps/khang/rigel_rep01/test_rep01.py
"""CPU checks of the R1 fusion and the experiment's fixed constants (no data, no GPU)."""

import torch

from exps.khang.rigel_rep01 import r1 as R1
from exps.khang.rigel_rep01 import run as RUN
from rigel_cad.config import RigelConfig


def test_fuse_unit_norm_and_dims():
    g = torch.Generator().manual_seed(0)
    gc, ge = torch.randn(50, 768, generator=g) * 3, torch.randn(50, 768, generator=g) * 0.2
    z = R1.fuse(gc, ge)
    assert z.shape == (50, 768) and z.dtype == torch.float32
    assert torch.allclose(z.norm(dim=-1), torch.ones(50), atol=1e-6)


def test_fuse_is_scale_invariant_per_group():
    """Each group is normalised before fusion: rescaling one group does not change R1."""
    g = torch.Generator().manual_seed(1)
    gc, ge = torch.randn(20, 768, generator=g), torch.randn(20, 768, generator=g)
    assert torch.allclose(R1.fuse(gc, ge), R1.fuse(7.0 * gc, 0.01 * ge), atol=1e-6)


def test_fuse_reduces_to_canonical_when_groups_align():
    g = torch.Generator().manual_seed(2)
    gc = torch.randn(10, 768, generator=g)
    assert torch.allclose(R1.fuse(gc, 2.5 * gc), torch.nn.functional.normalize(gc, dim=-1), atol=1e-6)


def test_fuse_is_bisector():
    """R1 has equal cosine to both unit groups (equal weights)."""
    g = torch.Generator().manual_seed(3)
    gc, ge = torch.randn(10, 768, generator=g), torch.randn(10, 768, generator=g)
    z = R1.fuse(gc, ge)
    uc, ue = torch.nn.functional.normalize(gc, dim=-1), torch.nn.functional.normalize(ge, dim=-1)
    assert torch.allclose((z * uc).sum(-1), (z * ue).sum(-1), atol=1e-6)


def test_blocks_and_capacities():
    assert R1.EARLY == (2, 3, 4, 5) and R1.CURRENT == (6, 7, 8, 9) and R1.PREFIX == 5 and R1.N_TOK == 789
    assert set(R1.EARLY).isdisjoint(R1.CURRENT)
    assert RUN.CAP_Q4 == RigelConfig(budget_mib=8, storage='int4_triangular').key_capacity == 18672
    assert RUN.CAP_F4 == 21732 and RUN.BUDGET == 8388608


def test_long_orders():
    a, b, c = RUN.long_order('a'), RUN.long_order('b'), RUN.long_order('c')
    assert len(a) == len(b) == len(c) == 27 and sorted(a) == sorted(b) == sorted(c)
    assert a[:15] == [f'mvtec/{x}' for x in sorted(x.split('/')[1] for x in a[:15])] and b == a[::-1]
    assert c[:4] == ['mvtec/bottle', 'visa/candle', 'mvtec/cable', 'visa/capsules'] and c[-3:] == [
        'mvtec/transistor',
        'mvtec/wood',
        'mvtec/zipper',
    ]
