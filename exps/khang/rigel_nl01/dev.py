# exps/khang/rigel_nl01/dev.py
"""RIGEL-NL-01 Phase 1: normal-only mechanism gate on the registered development split (SPEC.md §5.1).

python -B -m exps.khang.rigel_nl01.dev audit        # GPU: determinism + save/load/continue (MPDD), bitwise
python -B -m exps.khang.rigel_nl01.dev run [ds...]  # GPU: FIT -> memory, EVAL -> held-out normal diagnostics
python -B -m exps.khang.rigel_nl01.dev gate         # CPU: registered P1 gate -> P1_GATE.json
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

from exps.khang.rigel_cc01 import run as CC
from exps.khang.rigel_nl01.sc import SCRigelCAD
from rigel_cad import RigelCAD, RigelConfig, ops

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'results/rigel_cad/nl01/dev'
DSETS = ['mvtec', 'visa', 'mpdd']
SEED = 2711
D = 768


def log(*a):
    s = time.strftime('%H:%M:%S') + ' ' + ' '.join(str(x) for x in a)
    print(s, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / 'dev.log', 'a') as f:
        f.write(s + '\n')


def wj(p, o):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(o, indent=1, default=float))


def h(*ts):
    x = hashlib.sha256()
    for t in ts:
        x.update(t.contiguous().cpu().numpy().tobytes())
    return x.hexdigest()[:24]


def tokens(t, paths):
    from exps.khang.nl03_multirate_01 import run as RN

    return RN.fit_tokens(CC.G_(), t, order=sorted(paths))[0]


def roles(t):
    from exps.khang.nl03_multirate_01 import spec as SP

    return SP.splits(CC.G_(), t)


def arms():
    q = RigelConfig(budget_mib=8, storage='int4_triangular', seed=SEED)
    v = RigelConfig(budget_mib=8, storage='fp16', seed=SEED)
    return {'Q4T': RigelCAD(q), 'SC4': SCRigelCAD(q), 'V1': RigelCAD(v), 'SC16': SCRigelCAD(v)}


def write(name, m, fit, x16, t):
    if name.startswith('SC'):
        m.write_task_sc(fit, x16, t)
    else:
        m.write_task(fit, t)


def fast_sig(m):
    f = m.fast
    return h(f.q, f.scale) if m.config.storage == 'int4_triangular' else h(f.keys)


@torch.no_grad()
def heldout(m, xe):
    """Held-out normal diagnostics of one task under the model's current state.
    r = (q - m*) W with m* the whitened-nearest stored key (the scoring rule). Returns
      nll_profile: mean Gaussian NLL of the residuals with the covariance shape of the slow level and its scale
                   profiled out (scale-free): d/2 + d/2 log(2 mean(e) / d) - log det W   [nats / token, + const]
      sphericity:  geometric / arithmetic mean of the eigenvalues of Cov(r)   (1 = perfectly whitened)
      mean_e:      mean energy 0.5 ||r||^2."""
    S = m.slow.matrix()
    W64 = ops.whitener(S, m.slow.n)[0]
    logdet = float(torch.linalg.slogdet(W64)[1])
    W = W64.float().cuda()
    K = m.fast.keys.float().cuda()
    mw = K @ W
    C = torch.zeros(D, D, dtype=torch.float64, device='cuda')
    es = []
    for i in range(0, len(xe), 512):
        qw = xe[i : i + 512].cuda().float() @ W
        j = ops.sqdist(qw, mw).argmin(1)
        r = qw - mw[j]
        es.append(0.5 * r.pow(2).sum(1))
        C += (r.T @ r).double()
    e = torch.cat(es)
    lam = torch.linalg.eigvalsh((C / len(e)).cpu()).clamp_min(1e-30)
    me = float(e.mean())
    return {
        'nll_profile': D / 2 + D / 2 * math.log(2 * me / D) - logdet,
        'sphericity': float(torch.exp(torch.log(lam).mean()) / lam.mean()),
        'mean_e': me,
        'n_tokens': len(e),
    }


def run(ds):
    order = CC.order_of(ds, 'a')
    A = arms()
    ev, rows = {}, {}
    t0 = time.time()
    for l, t in enumerate(order):
        rl = roles(t)
        x = tokens(t, rl['FIT'])
        fit = RigelCAD(RigelConfig(seed=SEED)).compute_fit(x)
        for n, m in A.items():
            write(n, m, fit, x, t)
        sig = {n: fast_sig(m) for n, m in A.items()}
        ev[t] = tokens(t, rl['EVAL']).cpu()
        acq = {n: heldout(m, ev[t]) for n, m in A.items()}
        rows[t] = {
            'n_fit_images': len(rl['FIT']),
            'n_eval_images': len(rl['EVAL']),
            'acq': acq,
            'fast_equal_q4t_sc4': sig['Q4T'] == sig['SC4'],
            'fast_equal_v1_sc16': sig['V1'] == sig['SC16'],
            'bytes': {n: m.persistent_bytes() for n, m in A.items()},
        }
        log(
            'P1',
            ds,
            l,
            t,
            'fast==',
            rows[t]['fast_equal_q4t_sc4'],
            rows[t]['fast_equal_v1_sc16'],
            {n: round(v['nll_profile'], 2) for n, v in acq.items()},
        )
        del x
        torch.cuda.empty_cache()
    for t in order:
        rows[t]['final'] = {n: heldout(m, ev[t]) for n, m in A.items()}
    macro = lambda stage, n, k: float(np.mean([rows[t][stage][n][k] for t in order]))
    summ = {n: {f'{s}_{k}': macro(s, n, k) for s in ('acq', 'final') for k in ('nll_profile', 'sphericity')} for n in A}
    out = {
        'dataset': ds,
        'order': order,
        'seed': SEED,
        'tasks': rows,
        'summary': summ,
        'all_fast_equal': all(r['fast_equal_q4t_sc4'] and r['fast_equal_v1_sc16'] for r in rows.values()),
        'bytes_equal': all(
            r['bytes']['Q4T'] == r['bytes']['SC4'] and r['bytes']['V1'] == r['bytes']['SC16'] for r in rows.values()
        ),
        'seconds': time.time() - t0,
    }
    wj(OUT / f'P1_{ds}.json', out)
    log('P1 DONE', ds, json.dumps(summ))


@torch.no_grad()
def audit():
    """Determinism (two SC4 runs, bitwise state) and save -> load -> continue (MPDD, after task 3 of 6), full train
    tokens and cached shipped fits (the Phase 2 inputs)."""
    ds = 'mpdd'
    order = CC.order_of(ds, 'a')
    fits = [CC.fit_of(ds, t.split('/')[1], SEED)[0] for t in order]
    xs = [CC.train_x16(t).cpu() for t in order]
    cfg = RigelConfig(budget_mib=8, storage='int4_triangular', seed=SEED)
    from rigel_cad.model import TaskFit

    tf = lambda f: TaskFit(f.keys16.cuda(), f.S, f.n, f.n_tokens)

    def full():
        m = SCRigelCAD(cfg)
        for t, f, x in zip(order, fits, xs):
            m.write_task_sc(tf(f), x.cuda(), t)
        return m

    a, b = full(), full()
    sig = lambda m: (h(m.fast.q, m.fast.scale), h(m.slow.S_tri), m.slow.n)
    half = SCRigelCAD(cfg)
    for t, f, x in zip(order[:3], fits[:3], xs[:3]):
        half.write_task_sc(tf(f), x.cuda(), t)
    p = OUT / 'audit_sc4_after3.rigel'
    half.save(p)
    r = SCRigelCAD.load(p)
    for t, f, x in zip(order[3:], fits[3:], xs[3:]):
        r.write_task_sc(tf(f), x.cuda(), t)
    q = torch.cat([x[: 784 * 4] for x in xs]).cuda()
    res = {
        'deterministic': sig(a) == sig(b),
        'resume_bitwise': sig(a) == sig(r),
        'resume_energy_equal': bool(torch.equal(a.patch_energy(q), r.patch_energy(q))),
        'file_bytes_after3': p.stat().st_size,
        'payload_bytes_after3': half.persistent_bytes(),
        'final_state_sig': sig(a),
    }
    wj(OUT / 'AUDIT.json', res)
    log('AUDIT', res)


def gate():
    """Registered P1 gate (SPEC.md §5.1)."""
    P = {ds: json.loads((OUT / f'P1_{ds}.json').read_text()) for ds in DSETS}
    mech = {ds: P[ds]['all_fast_equal'] and P[ds]['bytes_equal'] for ds in DSETS}
    au = json.loads((OUT / 'AUDIT.json').read_text())
    d_nll = {
        ds: P[ds]['summary']['SC4']['final_nll_profile'] - P[ds]['summary']['Q4T']['final_nll_profile'] for ds in DSETS
    }
    d_sph = {
        ds: P[ds]['summary']['SC4']['final_sphericity'] - P[ds]['summary']['Q4T']['final_sphericity'] for ds in DSETS
    }
    mech_ok = all(mech.values()) and au['deterministic'] and au['resume_bitwise'] and au['resume_energy_equal']
    h1 = sum(v < 0 for v in d_nll.values()) >= 2
    h2 = sum(v > 0 for v in d_sph.values()) >= 2
    verdict = 'BLOCKED' if not mech_ok else ('P1_PASS' if h1 and h2 else 'NL_CANDIDATE_REJECTED')
    out = {
        'verdict': verdict,
        'mechanical': mech,
        'audit': au,
        'd_final_nll_profile_SC4_minus_Q4T': d_nll,
        'd_final_sphericity_SC4_minus_Q4T': d_sph,
        'H1_nll_2of3': h1,
        'H2_sphericity_2of3': h2,
        'descriptive_fp16': {
            ds: {k: P[ds]['summary']['SC16'][k] - P[ds]['summary']['V1'][k] for k in P[ds]['summary']['V1']}
            for ds in DSETS
        },
    }
    wj(OUT / 'P1_GATE.json', out)
    log('P1 GATE', verdict, d_nll, d_sph)


if __name__ == '__main__':
    w = sys.argv[1]
    if w == 'audit':
        audit()
    elif w == 'run':
        for d in sys.argv[2:] or DSETS:
            run(d)
    elif w == 'gate':
        gate()
