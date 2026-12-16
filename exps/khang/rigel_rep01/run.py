# exps/khang/rigel_rep01/run.py
"""RIGEL-REP-01 driver (SPEC.md). Stages:

python -B -m exps.khang.rigel_rep01.run extract                 # GPU: R1 tokens of MVTec / VisA / MPDD (train + test)
python -B -m exps.khang.rigel_rep01.run audit                   # Phase 1 correctness C1-C6 (+ encoder timing)
python -B -m exps.khang.rigel_rep01.run cell <ds> <o> <seed>    # GPU: 6 arms, fits, grids, bytes, runtime, C7 parity
python -B -m exps.khang.rigel_rep01.run metrics <ds> <o> <seed> # CPU: per-stage Pixel AP / Image AUROC (+ bootstrap, o=a)
python -B -m exps.khang.rigel_rep01.run gate2 | gate3           # registered gates (SPEC §7)
python -B -m exps.khang.rigel_rep01.run long <a|b|c>            # GPU: Task C 27-task stream (canonical, 4 arms)
"""

from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import torch

from exps.khang.rigel_rep01 import r1 as R1
from rigel_cad import data as DATA
from rigel_cad import ops, storage
from rigel_cad.config import KEY4_BYTES, SLOW_TRI_BYTES, TOKEN_DIM, TOKENS_PER_IMAGE, MiB, RigelConfig
from rigel_cad.model import INT4_TRI, FastKeyMemory, RigelCAD, TaskFit
from utils.paths import CACHE_ROOT

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'results/rigel_cad/rep01'
CACHE = CACHE_ROOT / 'rigel_rep01'
CC_CACHE = CACHE_ROOT / 'rigel_cc01'
CC_OUT = ROOT / 'results/hope_cad/rigel_cc01'
SPEC = ROOT / 'exps/khang/rigel_rep01/SPEC.md'
LEDGER = OUT / 'LEDGER.txt'
DATA_ROOT = {'mvtec': ROOT / 'data/mvtec', 'visa': ROOT / 'data/visa', 'mpdd': ROOT / 'data/mpdd'}
DSETS = ['mvtec', 'visa', 'mpdd']
BUDGET = 8 * MiB
CAP_Q4 = (BUDGET - SLOW_TRI_BYTES) // KEY4_BYTES  # 18,672
CAP_F4 = BUDGET // KEY4_BYTES  # 21,732
ARMS = ['E0', 'F0', 'E0I', 'E1', 'F1', 'E1I']
LONG_ARMS = ['Q4T', 'V1', 'F4', 'Q4TI']
D = TOKEN_DIM


# ---------------------------------------------------------------------------------------------- utilities
def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


def log(*a):
    s = time.strftime('%H:%M:%S') + ' ' + ' '.join(str(x) for x in a)
    print(s, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / 'rep01.log', 'a') as f:
        f.write(s + '\n')


def wj(p, o):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(o, indent=1, default=float))


def rj(p):
    return json.loads(Path(p).read_text())


def spec_ok():
    if not LEDGER.exists():
        raise SystemExit('STOP: no ledger (SPEC not registered)')
    reg = [l.split()[1] for l in LEDGER.read_text().splitlines() if l.startswith('SPEC.md ')]
    s = sha(SPEC)
    if not reg or s != reg[0]:
        raise SystemExit('STOP: SPEC.md changed after registration')
    return s


def guard():
    """No-op: the original runs checked free disk space on the lab machine here."""


def CC():
    from exps.khang.rigel_cc01 import run as cc

    return cc


def split(ds, c):
    return DATA.category_split(ds, DATA_ROOT[ds], c)


def tok_path(ds, c, part):
    return CACHE / 'tokens' / ds / f'{c}_{part}.pt'


def r1_tokens(ds, c, part):
    tr, te = split(ds, c)
    rows = [s.relative_path for s in (tr if part == 'train' else te)]
    return R1.load_tokens(tok_path(ds, c, part), rows)


def order_of(ds, o):
    od = CC().order_of(ds, o)
    pk = [f'{ds}/{c}' for c in DATA.stream_orders(ds)[o]]
    if list(od) != pk:
        raise SystemExit(f'STOP: order mismatch {ds} {o}')
    return list(od)


def to_fit(f):
    return TaskFit(keys16=f.keys16.cuda(), S=f.S, n=int(f.n), n_tokens=int(f.n_tokens))


def c0_fit(ds, c, seed):
    f, fit_s, src = CC().fit_of(ds, c, seed)
    return to_fit(f), float(fit_s), src


@torch.no_grad()
def r1_fit(ds, c, seed, x16=None):
    p = CACHE / 'fit' / ds / f'{c}_s{seed}.pt'
    if p.exists():
        d = torch.load(p, weights_only=True)
        return TaskFit(d['keys16'].cuda(), d['S'], int(d['n']), int(d['n_tokens'])), float(d['fit_s']), str(p)
    x16 = r1_tokens(ds, c, 'train').reshape(-1, D) if x16 is None else x16
    x16 = x16.cuda()
    torch.cuda.synchronize()
    t0 = time.time()
    f = RigelCAD(RigelConfig(seed=seed)).compute_fit(x16)
    torch.cuda.synchronize()
    dt = time.time() - t0
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'keys16': f.keys16.cpu(), 'S': f.S, 'n': f.n, 'n_tokens': f.n_tokens, 'fit_s': dt}, p)
    del x16
    return TaskFit(f.keys16, f.S, f.n, f.n_tokens), dt, str(p)


# ---------------------------------------------------------------------------------------------- arms
class Q4Arm:
    """RIGEL-CAD 1.1.1 Q4T (or fp16 v1) at 8 MiB, history kept; W = I scoring on the same keys on request."""

    def __init__(self, seed, storage_name=INT4_TRI):
        self.m = RigelCAD(RigelConfig(budget_mib=8, storage=storage_name, seed=seed), keep_history=True)
        self.write_s = 0.0

    def write(self, fit, name):
        torch.cuda.synchronize()
        t0 = time.time()
        self.m.write_task(fit, name)
        torch.cuda.synchronize()
        self.write_s += time.time() - t0

    def keys(self, l):
        return self.m.state_at(l).keys.cuda().float()

    def W(self, l):
        return self.m.state_at(l).W

    def energy(self, l, q, ident=False):
        st = self.m.state_at(l)
        keys = st.keys.cuda().float()
        if ident:
            return ops.energy_euclidean(q, keys)
        return ops.energy_whitened(q, keys, st.W.cuda())

    def n_keys(self, l):
        return len(self.m.state_at(l).keys)

    def bytes(self, l):
        return self.m.history[l].bytes

    @property
    def fast(self):
        return self.m.fast


class F4Arm:
    """int4 fast-only control: the package int4 write rule (FastKeyMemory, storage int4), capacity B / 386, no slow
    statistic, Euclidean energy (identical to exps/khang/rigel_cc01/cc.py::ArmF4)."""

    def __init__(self, seed):
        self.mem = FastKeyMemory(CAP_F4, 'kcenter', seed, 'cuda', storage=INT4_TRI)
        self.hist = []
        self.write_s = 0.0

    def write(self, fit, name):
        torch.cuda.synchronize()
        t0 = time.time()
        self.mem.write(fit.keys16.cuda())
        torch.cuda.synchronize()
        self.write_s += time.time() - t0
        self.hist.append(self.mem.packed())

    def keys(self, l):
        q4, s = self.hist[l]
        return storage.dequantize(storage.unpack4(q4.cuda()), s.cuda())

    def energy(self, l, q, ident=True):
        return ops.energy_euclidean(q, self.keys(l))

    def n_keys(self, l):
        return len(self.hist[l][1])

    def bytes(self, l):
        return self.n_keys(l) * KEY4_BYTES

    @property
    def fast(self):
        return self.mem


def payload_q4(m: RigelCAD):
    q4, sc = m.fast.packed()
    return q4.numel() * q4.element_size() + sc.numel() * sc.element_size() + m.slow.S_tri.numel() * 4 + 8


def payload_f4(a: F4Arm):
    q4, sc = a.hist[-1]
    return q4.numel() * q4.element_size() + sc.numel() * sc.element_size()


# ---------------------------------------------------------------------------------------------- extract
@torch.no_grad()
def extract():
    guard()
    enc = R1.R1Encoder()
    t_all = time.time()
    for ds in DSETS:
        for c in DATA.CATEGORIES[ds]:
            tr, te = split(ds, c)
            for part, rows in (('train', tr), ('test', te)):
                p = tok_path(ds, c, part)
                if p.exists() and p.with_suffix('.json').exists():
                    continue
                rel = [s.relative_path for s in rows]
                t0 = time.time()
                tok = enc.encode_both([DATA_ROOT[ds] / r for r in rel])
                R1.save_tokens(p, rel, tok, time.time() - t0)
                log('EXTRACT', ds, c, part, len(rel), '%.0fs' % (time.time() - t0))
                del tok
            guard()
    log('EXTRACT DONE %.0fs' % (time.time() - t_all))


# ---------------------------------------------------------------------------------------------- Phase 1 audit
@torch.no_grad()
def audit():
    sha0 = spec_ok()
    from exps.khang.dinomaly import encoder as DE
    from rigel_cad.encoders import CHECKPOINTS, RigelDinoEncoder

    res = {'spec_sha256': sha0}
    enc = R1.R1Encoder()
    tr_b, _ = split('mvtec', 'bottle')
    _, te_c = split('visa', 'candle')
    paths = [DATA_ROOT['mvtec'] / s.relative_path for s in tr_b[:8]] + [
        DATA_ROOT['visa'] / s.relative_path for s in te_c[:8]
    ]
    x = torch.stack([enc.preprocess(p) for p in paths]).cuda()
    canon, r1 = [], []
    for i in range(0, 16, 8):
        c_, r_ = enc.both(x[i : i + 8])
        canon.append(c_)
        r1.append(r_)
    canon, r1 = torch.cat(canon), torch.cat(r1)
    pkg = torch.cat([RigelDinoEncoder.tokens(enc, x[i : i + 8]) for i in range(0, 16, 8)])
    # C1a: one-pass canonical branch == package encoder (same model object, block_mean path)
    c1a = bool(torch.equal(canon, pkg))
    # C1b: vs the locked canonical caches (first 8 train rows of mvtec/bottle, first 8 test rows of visa/candle)
    cc = CC()
    x16 = cc.train_x16('mvtec/bottle')[: 8 * TOKENS_PER_IMAGE].cpu().reshape(8, TOKENS_PER_IMAGE, D)
    qv, rows_v = cc.test_tokens('visa', 'candle')
    assert rows_v == [s.relative_path for s in te_c], 'visa/candle test rows differ from package'
    lock = torch.cat([x16, qv[: 8 * TOKENS_PER_IMAGE].cpu().reshape(8, TOKENS_PER_IMAGE, D)])
    dlt = (canon.cpu().float() - lock.float()).abs()
    res['C1'] = {
        'canon_branch_eq_package_bitwise': c1a,
        'vs_locked_max_abs': float(dlt.max()),
        'vs_locked_frac_diff': float((dlt > 0).float().mean()),
    }
    res['C1']['ok'] = c1a and res['C1']['vs_locked_max_abs'] <= 2.5e-4 and res['C1']['vs_locked_frac_diff'] <= 1e-3
    # C2/C3: independent reference implementation (exps/khang/dinomaly/encoder.py), prefix sliced
    ref = DE.load(str(CHECKPOINTS['dinov2_vitb14_reg4'][0]), 'base', 'cuda')
    rr = []
    for i in range(0, 16, 8):
        g = ref.groups(x[i : i + 8])  # [B, 2, 789, 768]: (2-5), (6-9)
        ge, gc = g[:, 0, 5:].float(), g[:, 1, 5:].float()
        uc = torch.nn.functional.normalize(gc.reshape(-1, D).float(), dim=-1)
        ue = torch.nn.functional.normalize(ge.reshape(-1, D).float(), dim=-1)
        rr.append(torch.nn.functional.normalize(0.5 * uc + 0.5 * ue, dim=-1).half().reshape(-1, TOKENS_PER_IMAGE, D))
    rr = torch.cat(rr)
    nrm = r1.float().norm(dim=-1)
    res['C2'] = {
        'r1_eq_reference_bitwise': bool(torch.equal(r1, rr)),
        'r1_vs_reference_max_abs': float((r1.float() - rr.float()).abs().max()),
        'shape': list(r1.shape),
        'dtype': str(r1.dtype),
        'finite': bool(torch.isfinite(r1).all()),
        'norm_min': float(nrm.min()),
        'norm_max': float(nrm.max()),
    }
    res['C2']['ok'] = (
        res['C2']['r1_eq_reference_bitwise']
        and res['C2']['finite']
        and res['C2']['shape'] == [16, 784, 768]
        and abs(res['C2']['norm_min'] - 1) <= 1e-3
        and abs(res['C2']['norm_max'] - 1) <= 1e-3
    )
    res['C3'] = {'prefix_tokens': R1.PREFIX, 'tokens_in': R1.N_TOK, 'ok': res['C2']['r1_eq_reference_bitwise']}
    del ref
    # C4 determinism
    r1b = torch.cat([enc.both(x[i : i + 8])[1] for i in range(0, 16, 8)])
    res['C4'] = {'ok': bool(torch.equal(r1, r1b))}
    # descriptive: cosine between canonical and early-group unit tokens
    gc, ge = enc.groups(x[:8])
    cs = torch.nn.functional.cosine_similarity(gc.reshape(-1, D), ge.reshape(-1, D), dim=-1)
    cr = torch.nn.functional.cosine_similarity(r1[:8].float().reshape(-1, D), canon[:8].float().reshape(-1, D), dim=-1)
    res['diag_tokens'] = {
        'cos_gcurrent_gearly_mean': float(cs.mean()),
        'cos_gcurrent_gearly_p05': float(cs.quantile(0.05)),
        'cos_r1_canonical_mean': float(cr.mean()),
    }
    # encoder timing (A7): same 64 preprocessed images, canonical package path vs one-pass R1
    tr_c, _ = split('mvtec', 'carpet')
    xt = torch.stack([enc.preprocess(DATA_ROOT['mvtec'] / s.relative_path) for s in tr_c[:64]])
    tim = {}
    for name, fn in (('canonical', lambda b: RigelDinoEncoder.tokens(enc, b)), ('r1', lambda b: enc.both(b)[1])):
        fn(xt[:8].cuda())
        best = []
        for rep in range(3):
            torch.cuda.synchronize()
            t0 = time.time()
            for i in range(0, 64, 8):
                fn(xt[i : i + 8].cuda())
            torch.cuda.synchronize()
            best.append((time.time() - t0) / 64)
        tim[name] = min(best)
    tim['ratio'] = tim['r1'] / tim['canonical']
    res['encoder_s_per_img'] = tim
    del enc
    torch.cuda.empty_cache()
    # C5/C6 on MPDD (R1 fits), plus fit-time ratio canonical vs R1 (fresh, same tasks)
    ds, seed = 'mpdd', 2711
    order = order_of(ds, 'a')
    fits1 = [r1_fit(ds, t.split('/')[1], seed)[0] for t in order]
    ft = {'canonical': 0.0, 'r1': 0.0}
    fresh_eq = []
    for t in order[:3]:
        c = t.split('/')[1]
        for name, xx in (('canonical', cc.train_x16(t)), ('r1', r1_tokens(ds, c, 'train').reshape(-1, D).cuda())):
            torch.cuda.synchronize()
            t0 = time.time()
            f = RigelCAD(RigelConfig(seed=seed)).compute_fit(xx)
            torch.cuda.synchronize()
            ft[name] += time.time() - t0
            if name == 'canonical':
                fresh_eq.append(bool(torch.equal(f.keys16.cpu(), cc.fit_of(ds, c, seed)[0].keys16.cpu())))
            del xx, f
    ft['ratio'] = ft['r1'] / ft['canonical']
    ft['canonical_fresh_eq_cached'] = fresh_eq
    res['fit_s_3tasks'] = ft
    cfg = RigelConfig(budget_mib=8, storage=INT4_TRI, seed=seed)
    full = RigelCAD(cfg)
    by = []
    for t, f in zip(order, fits1):
        full.write_task(f, t)
        by.append(full.persistent_bytes())
    half = RigelCAD(cfg)
    for t, f in zip(order[:3], fits1[:3]):
        half.write_task(f, t)
    p = CACHE / 'audit' / 'E1_mpdd_after3.rigel'
    half.save(p)
    rs = RigelCAD.load(p)
    for t, f in zip(order[3:], fits1[3:]):
        rs.write_task(f, t)
    q = r1_tokens(ds, 'tubes', 'test')[:4].reshape(-1, D)
    sig = lambda m: (m.fast.q.cpu(), m.fast.scale.cpu(), m.slow.S_tri.cpu(), m.slow.n)
    a_, b_ = sig(full), sig(rs)
    f4 = F4Arm(seed)
    for t, f in zip(order, fits1):
        f4.write(f, t)
    res['C5'] = {
        'bytes_per_stage_E1': by,
        'cap_q4': CAP_Q4,
        'cap_f4': CAP_F4,
        'final_keys_E1': len(full.fast),
        'payload_E1': payload_q4(full),
        'formula_E1': len(full.fast) * KEY4_BYTES + SLOW_TRI_BYTES,
        'payload_F1': payload_f4(f4),
        'formula_F1': f4.n_keys(len(order) - 1) * KEY4_BYTES,
        'file_bytes_after3': p.stat().st_size,
    }
    res['C5']['ok'] = (
        max(by) <= BUDGET
        and res['C5']['payload_E1'] == res['C5']['formula_E1']
        and res['C5']['payload_F1'] == res['C5']['formula_F1']
        and res['C5']['formula_F1'] <= BUDGET
    )
    res['C6'] = {
        'resume_bitwise': all(torch.equal(u, v) for u, v in zip(a_[:3], b_[:3])) and a_[3] == b_[3],
        'resume_energy_equal': bool(torch.equal(full.patch_energy(q), rs.patch_energy(q))),
    }
    res['C6']['ok'] = res['C6']['resume_bitwise'] and res['C6']['resume_energy_equal']
    res['ok'] = all(res[k]['ok'] for k in ('C1', 'C2', 'C3', 'C4', 'C5', 'C6'))
    wj(OUT / 'AUDIT.json', res)
    log(
        'AUDIT',
        'PASS' if res['ok'] else 'FAIL',
        {k: res[k]['ok'] for k in ('C1', 'C2', 'C3', 'C4', 'C5', 'C6')},
        res['encoder_s_per_img'],
        res['fit_s_3tasks'],
    )


# ---------------------------------------------------------------------------------------------- one cell (GPU)
def tag_of(ds, o, seed):
    return f'{ds}_{o}{seed}'


@torch.no_grad()
def cell(ds, o='a', seed=2711):
    sha0 = spec_ok()
    guard()
    cc = CC()
    tag = tag_of(ds, o, seed)
    order = order_of(ds, o)
    T = len(order)
    A = {'E0': Q4Arm(seed), 'F0': F4Arm(seed), 'E1': Q4Arm(seed), 'F1': F4Arm(seed)}
    fit_s = {'E0': 0.0, 'E1': 0.0}
    nk = {a: [] for a in A}
    by = {a: [] for a in A}
    t0 = time.time()
    for l, t in enumerate(order):
        c = t.split('/')[1]
        f0, s0, _ = c0_fit(ds, c, seed)
        f1, s1, _ = r1_fit(ds, c, seed)
        fit_s['E0'] += s0
        fit_s['E1'] += s1
        for a in ('E0', 'F0'):
            A[a].write(f0, t)
        for a in ('E1', 'F1'):
            A[a].write(f1, t)
        for a in A:
            nk[a].append(A[a].n_keys(l))
            by[a].append(A[a].bytes(l))
            assert by[a][-1] <= BUDGET, (a, l, by[a][-1])
        del f0, f1
        torch.cuda.empty_cache()
        log('CELL', tag, l, c, {a: nk[a][-1] for a in A})
    t_learn = time.time() - t0
    src = {'E0': 'E0', 'E0I': 'E0', 'F0': 'F0', 'E1': 'E1', 'E1I': 'E1', 'F1': 'F1'}
    lat = {a: [] for a in ARMS}
    vram = {}
    parity = {'E0': {}, 'F0': {}}
    for j, t in enumerate(order):
        c = t.split('/')[1]
        q0, rows0 = cc.test_tokens(ds, c)
        _, te = split(ds, c)
        rows = [s.relative_path for s in te]
        assert list(rows0) == rows, (ds, c)
        q0 = q0.reshape(-1, D).cuda()
        q1 = r1_tokens(ds, c, 'test').reshape(-1, D).cuda()
        n = len(rows)
        for a in ARMS:
            arm, q = A[src[a]], (q0 if a.startswith(('E0', 'F0')) else q1)
            ident = a.endswith('I')
            gl = []
            if j == T - 1:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                base = torch.cuda.memory_allocated()
            for l in range(j, T):
                torch.cuda.synchronize()
                t1 = time.time()
                gl.append(arm.energy(l, q, ident) if isinstance(arm, Q4Arm) else arm.energy(l, q))
                torch.cuda.synchronize()
                lat[a].append((time.time() - t1) / n)
            if j == T - 1:
                vram[a] = int(torch.cuda.max_memory_allocated() - base)
            grid = torch.stack(gl).reshape(T - j, n, 28, 28).contiguous()
            p = CACHE / 'grids' / tag / a / f'{c}.pt'
            p.parent.mkdir(parents=True, exist_ok=True)
            torch.save({'rows': rows, 'grid': grid, 'stages': list(range(j, T)), 'task': t, 'pos': j}, p)
            lk = {'E0': 'Q4T', 'F0': 'F4'}.get(a)
            if lk and (CC_CACHE / 'grids' / tag / lk / f'{c}.pt').exists():
                rg = torch.load(CC_CACHE / 'grids' / tag / lk / f'{c}.pt', weights_only=True)
                parity[a][c] = bool(list(rg['rows']) == rows and torch.equal(rg['grid'], grid))
        del q0, q1
        torch.cuda.empty_cache()
        log('GRIDS', tag, c, 'parity', {a: parity[a].get(c) for a in parity})
    # persistence (physical bytes)
    acct = {}
    for a in ('E0', 'E1'):
        p = CACHE / 'states' / tag / f'{a}.rigel'
        A[a].m.save(p)
        acct[a] = {
            'n_keys': len(A[a].fast),
            'logical_max': max(by[a]),
            'payload': payload_q4(A[a].m),
            'file': p.stat().st_size,
        }
    for a in ('F0', 'F1'):
        q4, sc = A[a].hist[-1]
        p = CACHE / 'states' / tag / f'{a}.pt'
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save({'q4': q4, 'scale': sc}, p)
        acct[a] = {
            'n_keys': A[a].n_keys(T - 1),
            'logical_max': max(by[a]),
            'payload': payload_f4(A[a]),
            'file': p.stat().st_size,
        }
    rec = {
        'tag': tag,
        'dataset': ds,
        'order': order,
        'seed': seed,
        'n_keys': nk,
        'bytes_per_stage': by,
        'fit_s': fit_s,
        'write_s': {a: A[a].write_s for a in A},
        'update_s': {
            'E0': fit_s['E0'] + A['E0'].write_s,
            'E1': fit_s['E1'] + A['E1'].write_s,
            'F0': fit_s['E0'] + A['F0'].write_s,
            'F1': fit_s['E1'] + A['F1'].write_s,
        },
        'latency_ms_per_img_p50': {a: float(np.median(v) * 1e3) for a, v in lat.items()},
        'vram_scoring_peak': vram,
        'accounting': acct,
        'parity_locked': {a: {'cells': v, 'all': bool(v) and all(v.values())} for a, v in parity.items()},
        'learn_s': t_learn,
        'seconds': time.time() - t0,
        'spec_sha256': sha0,
    }
    wj(OUT / 'cells' / f'CELL_{tag}.json', rec)
    log('CELL DONE', tag, '%.0fs' % rec['seconds'], 'parity', {a: rec['parity_locked'][a]['all'] for a in parity})


# ---------------------------------------------------------------------------------------------- metrics (CPU)
def _metric_task(args):
    ds, gdir, t, j, arms, boot = args
    from rigel_cad import metrics as M

    c = t.split('/')[1]
    _, te = split(ds, c)
    cat = M.Category(DATA_ROOT[ds], te)
    bw = M.boot_weights(len(cat.rows), j) if boot else None
    res, boots = {}, {}
    t0 = time.time()
    for a in arms:
        d = torch.load(Path(gdir) / a / f'{c}.pt', weights_only=True)
        assert d['rows'] == cat.rows, (gdir, a, c)
        res[a], b = M.evaluate_category(cat, d['grid'], d['stages'], bw)
        if b is not None:
            boots[a] = b
    return t, res, boots, time.time() - t0


def locked_cc_metrics(tag):
    p = CC_OUT / f'METRICS_{tag}.json'
    return rj(p)['cells'] if p.exists() else None


def metrics(ds, o='a', seed=2711, procs=3):
    sha0 = spec_ok()
    tag = tag_of(ds, o, seed)
    rec = rj(OUT / 'cells' / f'CELL_{tag}.json')
    boot = o == 'a'
    lock = locked_cc_metrics(tag)
    # E0 metrics: recomputed at a|2711 (C7); elsewhere copied from the locked CC-01 Q4T metrics only when every E0 grid
    # of the cell is bitwise equal to the locked Q4T grid (identical inputs to a deterministic CPU metric).
    reuse_e0 = (o, seed) != ('a', 2711) and rec['parity_locked']['E0']['all'] and lock is not None and not boot
    arms = [a for a in ARMS if not (a == 'E0' and reuse_e0)]
    gdir = CACHE / 'grids' / tag
    args = [(ds, str(gdir), t, j, arms, boot) for j, t in enumerate(rec['order'])]
    res, boots, secs = {}, {}, {}
    T = len(rec['order'])
    with mp.get_context('spawn').Pool(procs) as pool:
        for t, r, b, dt in pool.imap_unordered(_metric_task, args):
            res[t], boots[t], secs[t] = r, b, dt
            log('METRIC', tag, t, {a: round(r[a][T - 1]['ap'], 4) for a in arms}, '%.0fs' % dt)
    if reuse_e0:
        for t in rec['order']:
            res[t]['E0'] = {int(l): {'ap': v['ap'], 'i_auroc': v['i_auroc']} for l, v in lock[t]['Q4T'].items()}
    out = {
        'tag': tag,
        'cells': res,
        'seconds': secs,
        'e0_source': 'locked CC-01 Q4T (bitwise grids)' if reuse_e0 else 'recomputed',
        'spec_sha256': sha0,
    }
    if lock is not None and not reuse_e0:
        mism = {}
        for a, la in (('E0', 'Q4T'), ('F0', 'F4')):
            if all(la in lock[t] for t in rec['order']):
                mism[a] = [
                    (t, l)
                    for t in rec['order']
                    for l, v in res[t][a].items()
                    if v['ap'] != lock[t][la][str(l)]['ap'] or v['i_auroc'] != lock[t][la][str(l)]['i_auroc']
                ]
        out['metric_parity_locked'] = {a: {'mismatches': m, 'ok': not m} for a, m in mism.items()}
    if boot:
        bp = CACHE / 'boot' / f'boot_{tag}.npz'
        bp.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(bp, **{f'{t}||{a}||{m}': v[m] for t, ba in boots.items() for a, v in ba.items() for m in v})
        out.update(boot_file=str(bp), boot_sha256=sha(bp))
    wj(OUT / 'metrics' / f'METRICS_{tag}.json', out)
    log('METRICS DONE', tag, out.get('metric_parity_locked'))


def summary(order, cells, a):
    from rigel_cad import metrics as M

    return M.stream_summary(order, {t: {int(l): v for l, v in cells[t][a].items()} for t in order})


def cell_summary(tag):
    rec = rj(OUT / 'cells' / f'CELL_{tag}.json')
    met = rj(OUT / 'metrics' / f'METRICS_{tag}.json')
    return rec, {a: summary(rec['order'], met['cells'], a) for a in ARMS}


def boot_delta(tag, a, b):
    """Paired bootstrap 95 % CI of the category-mean final-stage Pixel AP / Image AUROC difference a - b."""
    z = np.load(CACHE / 'boot' / f'boot_{tag}.npz')
    rec = rj(OUT / 'cells' / f'CELL_{tag}.json')
    out = {}
    for m in ('ap', 'auroc'):
        d = np.mean([z[f'{t}||{a}||{m}'] - z[f'{t}||{b}||{m}'] for t in rec['order']], axis=0)
        out[m] = [float(x) for x in np.nanpercentile(d, [2.5, 97.5])]
    return out


SUMKEYS = ('pixel_ap', 'image_auroc', 'forgetting_ap', 'acquisition_ap')


def deltas(S, a, b):
    return {k: S[a][k] - S[b][k] for k in SUMKEYS}


# ---------------------------------------------------------------------------------------------- gates
def gate2():
    sha0 = spec_ok()
    au = rj(OUT / 'AUDIT.json')
    rows, par = {}, {}
    for ds in DSETS:
        tag = tag_of(ds, 'a', 2711)
        rec, S = cell_summary(tag)
        met = rj(OUT / 'metrics' / f'METRICS_{tag}.json')
        par[ds] = {
            'E0_grids': rec['parity_locked']['E0']['all'],
            'F0_grids': rec['parity_locked']['F0']['all'],
            'metrics': {a: v['ok'] for a, v in met.get('metric_parity_locked', {}).items()},
            'bytes': all(max(v) <= BUDGET for v in rec['bytes_per_stage'].values()),
        }
        rows[ds] = {
            'summary': {a: {k: S[a][k] for k in SUMKEYS} for a in ARMS},
            'd_E1_E0': deltas(S, 'E1', 'E0'),
            'd_E1_F1': deltas(S, 'E1', 'F1'),
            'd_E1_E1I': deltas(S, 'E1', 'E1I'),
            'd_E0_F0': deltas(S, 'E0', 'F0'),
            'd_E0_E0I': deltas(S, 'E0', 'E0I'),
            'boot_E1_E0': boot_delta(tag, 'E1', 'E0'),
            'boot_E1_F1': boot_delta(tag, 'E1', 'F1'),
            'boot_E1_E1I': boot_delta(tag, 'E1', 'E1I'),
            'boot_E0_F0': boot_delta(tag, 'E0', 'F0'),
            'boot_E0_E0I': boot_delta(tag, 'E0', 'E0I'),
            'runtime': {
                'latency_ratio': rec['latency_ms_per_img_p50']['E1'] / rec['latency_ms_per_img_p50']['E0'],
                'update_ratio': rec['update_s']['E1'] / rec['update_s']['E0'],
                'vram_ratio': rec['vram_scoring_peak']['E1'] / rec['vram_scoring_peak']['E0'],
            },
            'per_task_final': {a: S[a]['per_task_final'] for a in ('E0', 'E1', 'F1', 'E1I', 'F0', 'E0I')},
        }
    dAP = {ds: rows[ds]['d_E1_E0']['pixel_ap'] for ds in DSETS}
    dAU = {ds: rows[ds]['d_E1_E0']['image_auroc'] for ds in DSETS}
    dFM = {ds: rows[ds]['d_E1_E0']['forgetting_ap'] for ds in DSETS}
    correct = au['ok'] and all(
        par[ds]['E0_grids'] and par[ds]['F0_grids'] and all(par[ds]['metrics'].values()) and par[ds]['bytes']
        for ds in DSETS
    )
    crit = {
        '1_correctness': correct,
        '2_mean_dAP_ge_0.0025': float(np.mean(list(dAP.values()))) >= 0.0025,
        '3_dAP_pos_ge2': sum(v > 0 for v in dAP.values()) >= 2,
        '4_no_dAP_lt_-0.010': min(dAP.values()) >= -0.010,
        '5_no_dAUROC_lt_-0.010': min(dAU.values()) >= -0.010,
        '6_no_dFM_gt_0.010': max(dFM.values()) <= 0.010,
    }
    inter = {
        ds: {
            'I_budget': rows[ds]['d_E1_F1']['pixel_ap'] - rows[ds]['d_E0_F0']['pixel_ap'],
            'I_same': rows[ds]['d_E1_E1I']['pixel_ap'] - rows[ds]['d_E0_E0I']['pixel_ap'],
        }
        for ds in DSETS
    }
    out = {
        'parity': par,
        'per_dataset': rows,
        'dAP': dAP,
        'dAUROC': dAU,
        'dFM': dFM,
        'mean_dAP': float(np.mean(list(dAP.values()))),
        'criteria': crit,
        'interaction': inter,
        'P2_PASS': all(crit.values()),
        'spec_sha256': sha0,
    }
    wj(OUT / 'P2_GATE.json', out)
    log('P2', 'PASS' if out['P2_PASS'] else 'FAIL', crit, {k: round(v, 4) for k, v in dAP.items()})


def gate3():
    sha0 = spec_ok()
    cells = [(ds, o, s) for ds in DSETS for o in 'abc' for s in (2711, 2712, 2713)]
    per = {}
    for ds, o, s in cells:
        tag = tag_of(ds, o, s)
        rec, S = cell_summary(tag)
        per[tag] = {
            'S': {a: {k: S[a][k] for k in SUMKEYS} for a in ARMS},
            'bytes_ok': all(max(v) <= BUDGET for v in rec['bytes_per_stage'].values())
            and all(v['payload'] <= BUDGET for v in rec['accounting'].values()),
            'lat': rec['latency_ms_per_img_p50'],
            'upd': rec['update_s'],
            'vram': rec['vram_scoring_peak'],
            'parity_E0': rec['parity_locked']['E0']['all'],
        }
    mean = lambda ds, a, k: float(
        np.mean([per[tag_of(ds, o, s)]['S'][a][k] for o in 'abc' for s in (2711, 2712, 2713)])
    )
    tab = {ds: {a: {k: mean(ds, a, k) for k in SUMKEYS} for a in ARMS} for ds in DSETS}
    d = lambda a, b, k: {ds: tab[ds][a][k] - tab[ds][b][k] for ds in DSETS}
    dAP, dAU, dFM = d('E1', 'E0', 'pixel_ap'), d('E1', 'E0', 'image_auroc'), d('E1', 'E0', 'forgetting_ap')
    pos_cells = sum(per[t]['S']['E1']['pixel_ap'] > per[t]['S']['E0']['pixel_ap'] for t in per)
    au = rj(OUT / 'AUDIT.json')
    ratio = lambda key, a, b: float(np.median([per[t][key][a] / per[t][key][b] for t in per]))
    rt = {
        'latency': ratio('lat', 'E1', 'E0'),
        'update': ratio('upd', 'E1', 'E0'),
        'vram': ratio('vram', 'E1', 'E0'),
        'encoder': au['encoder_s_per_img']['ratio'],
    }
    A = {
        'A1_mean_dAP_ge_0.005': float(np.mean(list(dAP.values()))) >= 0.005,
        'A2_dAP_pos_ge2': sum(v > 0 for v in dAP.values()) >= 2,
        'A3_no_dAP_lt_-0.005': min(dAP.values()) >= -0.005,
        'A4_no_dAUROC_lt_-0.005': min(dAU.values()) >= -0.005,
        'A5_no_dFM_gt_0.005': max(dFM.values()) <= 0.005,
        'A6_bytes': all(per[t]['bytes_ok'] for t in per),
        'A7_runtime': rt['latency'] <= 1.10 and rt['update'] <= 1.25 and rt['vram'] <= 1.10 and rt['encoder'] <= 1.10,
        'A8_correctness': au['ok'] and all(per[t]['parity_E0'] for t in per),
        'A9_pos_cells_ge18': pos_cells >= 18,
    }
    s1, s2 = d('E1', 'F1', 'pixel_ap'), d('E1', 'E1I', 'pixel_ap')
    Sg = {
        'S1_E1_gt_F1': float(np.mean(list(s1.values()))) > 0 and sum(v > 0 for v in s1.values()) >= 2,
        'S2_E1_gt_E1I': float(np.mean(list(s2.values()))) > 0 and sum(v > 0 for v in s2.values()) >= 2,
    }
    acc = all(
        A[k]
        for k in (
            'A1_mean_dAP_ge_0.005',
            'A2_dAP_pos_ge2',
            'A3_no_dAP_lt_-0.005',
            'A4_no_dAUROC_lt_-0.005',
            'A5_no_dFM_gt_0.005',
            'A9_pos_cells_ge18',
        )
    )
    if not A['A8_correctness']:
        verdict = 'BLOCKED'
    elif not acc:
        verdict = 'R1_REJECTED_KEEP_Q4T'
    elif A['A6_bytes'] and A['A7_runtime'] and all(Sg.values()):
        verdict = 'R1_PROMOTED'
    else:
        verdict = 'R1_SUPPORTED_NOT_PROMOTED'
    inter = {
        ds: {
            'I_budget': s1[ds] - (tab[ds]['E0']['pixel_ap'] - tab[ds]['F0']['pixel_ap']),
            'I_same': s2[ds] - (tab[ds]['E0']['pixel_ap'] - tab[ds]['E0I']['pixel_ap']),
        }
        for ds in DSETS
    }
    out = {
        'table': tab,
        'dAP': dAP,
        'dAUROC': dAU,
        'dFM': dFM,
        'mean_dAP': float(np.mean(list(dAP.values()))),
        'pos_cells': pos_cells,
        'runtime_ratio_median': rt,
        'A': A,
        'S': Sg,
        'E1_F1': s1,
        'E1_E1I': s2,
        'interaction': inter,
        'per_cell': per,
        'verdict': verdict,
        'spec_sha256': sha0,
    }
    wj(OUT / 'P3_GATE.json', out)
    log('P3', verdict, A, Sg)


# ---------------------------------------------------------------------------------------------- Task C (long stream)
def long_order(k='a'):
    mv = [f'mvtec/{c}' for c in DATA.MVTEC_CATEGORIES]
    vi = [f'visa/{c}' for c in DATA.VISA_CATEGORIES]
    if k == 'a':
        return mv + vi
    if k == 'b':
        return list(reversed(mv + vi))
    out = []
    for i in range(max(len(mv), len(vi))):
        out += ([mv[i]] if i < len(mv) else []) + ([vi[i]] if i < len(vi) else [])
    return out


class _Rec:
    """Records the selection returned by ops.greedy_kcenter (values unchanged) so key provenance can be tracked."""

    last = None
    orig = None


def _install_recorder():
    import rigel_cad.model as RM

    if _Rec.orig is None:
        _Rec.orig = RM.ops.greedy_kcenter

        def rec(x, n, seed, dim=128):
            r = _Rec.orig(x, n, seed, dim)
            _Rec.last = r
            return r

        RM.ops.greedy_kcenter = rec


def _tagged_write(arm, fit, name, tags, l):
    n_old = len(arm.fast)
    _Rec.last = None
    arm.write(fit, name)
    cand = torch.cat([tags, torch.full((len(fit.keys16),), l, dtype=torch.long)])
    if _Rec.last is not None:
        keep = torch.arange(len(cand))[_Rec.last.cpu().sort().values]
        cand = cand[keep]
    assert len(cand) == len(arm.fast), (len(cand), len(arm.fast), n_old)
    return cand


@torch.no_grad()
def long(k='a', seed=2711):
    sha0 = spec_ok()
    guard()
    cc = CC()
    _install_recorder()
    order = long_order(k)
    T = len(order)
    tag = f'long27_{k}{seed}'
    A = {'Q4T': Q4Arm(seed), 'V1': Q4Arm(seed, 'fp16'), 'F4': F4Arm(seed)}
    tags = {a: torch.empty(0, dtype=torch.long) for a in A}
    keys_per_task, nk, by, cover, drift, fit_s = (
        {a: [] for a in A},
        {a: [] for a in A},
        {a: [] for a in A},
        {a: [] for a in ('Q4T', 'V1', 'F4', 'Q4T_w', 'V1_w')},
        {'Q4T': [], 'V1': []},
        0.0,
    )
    samples = []
    t0 = time.time()
    for l, t in enumerate(order):
        ds, c = t.split('/')
        f, s_, _ = c0_fit(ds, c, seed)
        fit_s += s_
        x16 = cc.train_x16(t)
        g = torch.Generator().manual_seed(20261201 + DATA.CATEGORIES[ds].index(c) + (100 if ds == 'visa' else 0))
        samples.append(x16[torch.randperm(len(x16), generator=g)[:2048].to(x16.device)].float())
        del x16
        torch.cuda.empty_cache()
        for a in A:
            tags[a] = _tagged_write(A[a], f, t, tags[a], l)
            keys_per_task[a].append(torch.bincount(tags[a], minlength=T)[: l + 1].tolist())
            nk[a].append(A[a].n_keys(l))
            by[a].append(A[a].bytes(l))
            assert by[a][-1] <= BUDGET, (a, l, by[a][-1])
        for a in A:
            K = A[a].keys(l)
            cover[a].append([float(ops.sqdist(smp, K).min(1).values.mean()) for smp in samples])
            if a in ('Q4T', 'V1'):
                W = A[a].W(l).cuda()
                mw = K @ W
                cover[a + '_w'].append([float(ops.sqdist(smp @ W, mw).min(1).values.mean()) for smp in samples])
                if l > 0:
                    Wp = A[a].W(l - 1).cuda()
                    drift[a].append(float((W - Wp).norm() / Wp.norm()))
            del K
        log('LONG', tag, l, t, {a: nk[a][-1] for a in A})
    t_learn = time.time() - t0
    WT = {a: A[a].W(T - 1).cuda() for a in ('Q4T', 'V1')}
    drift_final = {a: [float((A[a].W(l).cuda() - WT[a]).norm() / WT[a].norm()) for l in range(T)] for a in WT}
    src = {'Q4T': ('Q4T', False), 'Q4TI': ('Q4T', True), 'V1': ('V1', False), 'F4': ('F4', True)}
    lat = {a: [] for a in LONG_ARMS}
    for j, t in enumerate(order):
        ds, c = t.split('/')
        q, rows = cc.test_tokens(ds, c)
        q = q.reshape(-1, D).cuda()
        n = len(rows)
        for a in LONG_ARMS:
            arm, ident = A[src[a][0]], src[a][1]
            gl = []
            for l in range(j, T):
                torch.cuda.synchronize()
                t1 = time.time()
                gl.append(arm.energy(l, q, ident))
                torch.cuda.synchronize()
                lat[a].append((time.time() - t1) / n)
            p = CACHE / 'long' / tag / a / f'{c}.pt'
            p.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    'rows': list(rows),
                    'grid': torch.stack(gl).reshape(T - j, n, 28, 28).contiguous(),
                    'stages': list(range(j, T)),
                    'task': t,
                    'pos': j,
                },
                p,
            )
        del q
        torch.cuda.empty_cache()
        log('LONG GRIDS', tag, t)
    acct = {}
    for a in ('Q4T', 'V1'):
        p = CACHE / 'long_states' / tag / f'{a}.rigel'
        A[a].m.save(p)
        acct[a] = {
            'n_keys': len(A[a].fast),
            'logical_max': max(by[a]),
            'file': p.stat().st_size,
            'payload': payload_q4(A[a].m) if a == 'Q4T' else len(A[a].fast) * 1536 + 768 * 768 * 4 + 8,
        }
    acct['F4'] = {'n_keys': A['F4'].n_keys(T - 1), 'logical_max': max(by['F4']), 'payload': payload_f4(A['F4'])}
    rec = {
        'tag': tag,
        'order': order,
        'seed': seed,
        'n_keys': nk,
        'bytes_per_stage': by,
        'keys_per_task': keys_per_task,
        'coverage_sqdist': cover,
        'drift_step': drift,
        'drift_to_final': drift_final,
        'fit_s': fit_s,
        'write_s': {a: A[a].write_s for a in A},
        'latency_ms_per_img_p50': {a: float(np.median(v) * 1e3) for a, v in lat.items()},
        'accounting': acct,
        'learn_s': t_learn,
        'seconds': time.time() - t0,
        'spec_sha256': sha0,
    }
    wj(OUT / 'long' / f'LONG_{tag}.json', rec)
    log('LONG DONE', tag, '%.0fs' % rec['seconds'])


def _long_metric_task(args):
    gdir, t, arms = args
    from rigel_cad import metrics as M

    ds, c = t.split('/')
    _, te = split(ds, c)
    cat = M.Category(DATA_ROOT[ds], te)
    res = {}
    t0 = time.time()
    for a in arms:
        d = torch.load(Path(gdir) / a / f'{c}.pt', weights_only=True)
        assert d['rows'] == cat.rows
        res[a] = M.evaluate_category(cat, d['grid'], d['stages'], None)[0]
    return t, res, time.time() - t0


def long_metrics(k='a', seed=2711, procs=3):
    sha0 = spec_ok()
    tag = f'long27_{k}{seed}'
    rec = rj(OUT / 'long' / f'LONG_{tag}.json')
    order, T = rec['order'], len(rec['order'])
    gdir = CACHE / 'long' / tag
    res = {}
    with mp.get_context('spawn').Pool(procs) as pool:
        for t, r, dt in pool.imap_unordered(_long_metric_task, [(str(gdir), t, LONG_ARMS) for t in order]):
            res[t] = r
            log('LONG METRIC', tag, t, {a: round(r[a][T - 1]['ap'], 4) for a in LONG_ARMS}, '%.0fs' % dt)
    S = {a: summary(order, res, a) for a in LONG_ARMS}
    sub = {}
    for a in LONG_ARMS:
        sub[a] = {}
        for ds in ('mvtec', 'visa'):
            ts = [t for t in order if t.startswith(ds)]
            fin = [res[t][a][T - 1]['ap'] for t in ts]
            fin_au = [res[t][a][T - 1]['i_auroc'] for t in ts]
            acq = [res[t][a][order.index(t)]['ap'] for t in ts]
            fm = [
                max(res[t][a][l]['ap'] for l in range(order.index(t), T - 1)) - res[t][a][T - 1]['ap']
                for t in ts
                if order.index(t) < T - 1
            ]
            sub[a][ds] = {
                'pixel_ap': float(np.mean(fin)),
                'image_auroc': float(np.mean(fin_au)),
                'acquisition_ap': float(np.mean(acq)),
                'forgetting_ap': float(np.mean(fm)) if fm else 0.0,
            }
        sub[a]['seen_mean_ap_per_stage'] = [
            float(np.mean([res[order[j]][a][l]['ap'] for j in range(l + 1)])) for l in range(T)
        ]
    # single-dataset stream reference (locked CC-01 a|2711): same categories learned without the other dataset
    ref = {}
    for ds in ('mvtec', 'visa'):
        lk = locked_cc_metrics(tag_of(ds, 'a', 2711))
        od = order_of(ds, 'a')
        ref[ds] = {la: float(np.mean([lk[t][la][str(len(od) - 1)]['ap'] for t in od])) for la in ('Q4T', 'V1', 'F4')}
    macro = {a: S[a]['pixel_ap'] for a in LONG_ARMS}
    positive = macro['Q4T'] > macro['F4'] and macro['Q4T'] > macro['Q4TI']
    out = {
        'tag': tag,
        'cells': res,
        'summary': {a: {k_: S[a][k_] for k_ in SUMKEYS} for a in LONG_ARMS},
        'per_task_final': {a: S[a]['per_task_final'] for a in LONG_ARMS},
        'by_dataset': sub,
        'single_stream_ref_locked': ref,
        'positive': positive,
        'spec_sha256': sha0,
    }
    wj(OUT / 'long' / f'LONG_METRICS_{tag}.json', out)
    log('LONG METRICS DONE', tag, {a: round(v, 4) for a, v in macro.items()}, 'positive', positive)


# ---------------------------------------------------------------------------------------------- diagnostics
@torch.no_grad()
def diag(seed=2711):
    """Normal-only, descriptive: per-task residual energy tr(S_t)/n_t, pooled-moment effective rank and condition,
    canonical vs R1 (a|2711 fits)."""
    spec_ok()
    out = {}
    for ds in DSETS:
        order = order_of(ds, 'a')
        rows = {}
        Ssum = {'E0': 0.0, 'E1': 0.0}
        nsum = {'E0': 0, 'E1': 0}
        for t in order:
            c = t.split('/')[1]
            f0 = c0_fit(ds, c, seed)[0]
            f1 = r1_fit(ds, c, seed)[0]
            rows[t] = {
                'E0_resid_energy': float(torch.trace(f0.S) / f0.n),
                'E1_resid_energy': float(torch.trace(f1.S) / f1.n),
                'coreset': len(f0.keys16),
            }
            for a, f in (('E0', f0), ('E1', f1)):
                Ssum[a] = Ssum[a] + f.S
                nsum[a] += f.n
        pooled = {}
        for a in ('E0', 'E1'):
            C = Ssum[a] / nsum[a]
            lam = torch.linalg.eigvalsh(C).clamp_min(1e-30)
            p_ = lam / lam.sum()
            Cs = ops.shrink(C)
            ls = torch.linalg.eigvalsh(Cs)
            pooled[a] = {
                'trace': float(lam.sum()),
                'eff_rank': float(torch.exp(-(p_ * p_.log()).sum())),
                'cond_shrunk': float(ls.max() / ls.min()),
                'top10_share': float(lam[-10:].sum() / lam.sum()),
            }
        out[ds] = {'per_task': rows, 'pooled': pooled}
    wj(OUT / 'DIAG.json', out)
    log('DIAG', {ds: {a: round(out[ds]['pooled'][a]['eff_rank'], 1) for a in ('E0', 'E1')} for ds in DSETS})


if __name__ == '__main__':
    cmd, *args = sys.argv[1:]
    conv = lambda a: int(a) if a.isdigit() else a
    {
        'extract': extract,
        'audit': audit,
        'cell': cell,
        'metrics': metrics,
        'gate2': gate2,
        'gate3': gate3,
        'long': long,
        'long_metrics': long_metrics,
        'diag': diag,
    }[cmd](*[conv(a) for a in args])
