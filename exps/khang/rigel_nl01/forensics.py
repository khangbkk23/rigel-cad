# exps/khang/rigel_nl01/forensics.py
"""RIGEL-NL-01 forensics (normal-only, no test labels): where does RIGEL-CAD 1.1.1 Q4T@8 lose?

python -B -m exps.khang.rigel_nl01.forensics memory   # GPU: key survival per task (Q4T@8, fp16@8), cached v1 fits
python -B -m exps.khang.rigel_nl01.forensics slow     # CPU: per-task residual moments vs the pooled slow statistic
python -B -m exps.khang.rigel_nl01.forensics classes  # CPU: per-class Q4T - V1 over the 27 locked CC-01 cells
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

from exps.khang.rigel_cc01 import run as CC
from rigel_cad import RigelCAD, RigelConfig, ops, storage
from rigel_cad.model import TaskFit

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'results/rigel_cad/nl01/forensics'
DSETS = ['mvtec', 'visa', 'mpdd']


def wj(p, o):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(o, indent=1, default=float))


def fits(ds, order='a', seed=2711):
    out = []
    for t in CC.order_of(ds, order):
        f = CC.fit_of(ds, t.split('/')[1], seed)[0]
        out.append((t, f))
    return out


@torch.no_grad()
def memory(ds, order='a', seed=2711):
    """Replay the shipped write rule with a task tag carried through every consolidation; check the replay equals the
    package state bitwise; report keys per task after every stage."""
    F = fits(ds, order, seed)
    T = len(F)
    res = {}
    for storage_name in ('int4_triangular', 'fp16'):
        cfg = RigelConfig(budget_mib=8, storage=storage_name, seed=seed)
        m = RigelCAD(cfg)
        cap = cfg.key_capacity
        tags = torch.empty(0, dtype=torch.long)
        per_stage = []
        for l, (t, f) in enumerate(F):
            k16 = f.keys16.cuda()
            m.write_task(TaskFit(k16, f.S, f.n, f.n_tokens), t)
            # replay of the selection with tags
            cand_tags = torch.cat([tags, torch.full((len(k16),), l)])
            if storage_name == 'int4_triangular':
                if l == 0:
                    rq, rs = storage.quantize4(k16)
                else:
                    qn, sn = storage.quantize4(k16)
                    rq, rs = torch.cat([rq, qn]), torch.cat([rs, sn])
                if len(rq) > cap:
                    sel = ops.greedy_kcenter(storage.dequantize(rq, rs), cap, seed=seed)
                    keep = torch.arange(len(rq))[sel.sort().values]
                    rq, rs, cand_tags = rq[keep.cuda()], rs[keep.cuda()], cand_tags[keep]
                ok = bool(torch.equal(rq, m.fast.q) and torch.equal(rs, m.fast.scale))
            else:
                rk = k16 if l == 0 else torch.cat([rk, k16])
                if len(rk) > cap:
                    sel = ops.greedy_kcenter(rk, cap, seed=seed)
                    keep = torch.arange(len(rk))[sel.sort().values]
                    rk, cand_tags = rk[keep.cuda()], cand_tags[keep]
                ok = bool(torch.equal(rk, m.fast.keys))
            tags = cand_tags
            cnt = torch.bincount(tags, minlength=T)[: l + 1].tolist()
            per_stage.append(
                {
                    'task': t,
                    'replay_bitwise': ok,
                    'n_keys': int(len(tags)),
                    'coreset': int(len(k16)),
                    'keys_per_task': cnt,
                }
            )
        names = [t for t, _ in F]
        fin = per_stage[-1]['keys_per_task']
        res[storage_name] = {
            'capacity': cap,
            'per_stage': per_stage,
            'final_keep_fraction': {names[i]: fin[i] / len(F[i][1].keys16) for i in range(T)},
            'all_replay_bitwise': all(s['replay_bitwise'] for s in per_stage),
            'first_binding_stage': next((s['task'] for s in per_stage if s['n_keys'] == cap), None),
        }
        print(
            ds,
            storage_name,
            'cap',
            cap,
            'bitwise',
            res[storage_name]['all_replay_bitwise'],
            'keep',
            {k.split('/')[1]: round(v, 2) for k, v in res[storage_name]['final_keep_fraction'].items()},
            flush=True,
        )
    wj(OUT / f'MEMORY_{ds}_{order}{seed}.json', res)


def slow(ds, order='a', seed=2711):
    """Per-task residual moments C_t = S_t / n_t against the pooled C = sum S / sum n (the shipped slow statistic)."""
    F = fits(ds, order, seed)
    S = sum(f.S for _, f in F)
    n = sum(f.n for _, f in F)
    C = S / n
    Cs = [f.S / f.n for _, f in F]
    Cb = sum(Cs) / len(Cs)  # task-uniform mixture moment
    W = ops.whitener(S, n)[0]
    Wb = ops.inv_sqrt_psd(ops.shrink(Cb))[0]
    ev = torch.linalg.eigvalsh(C)
    rows = {}
    for (t, f), Ct in zip(F, Cs):
        rows[t] = {
            'n_t': f.n,
            'images': f.n_tokens // 784,
            'weight_pooled': f.n / n,
            'weight_uniform': 1 / len(F),
            'trace_Ct': float(torch.trace(Ct)),
            'rel_fro_Ct_vs_pooled': float((Ct - C).norm() / C.norm()),
            # mean whitened residual energy of task t under the pooled metric: tr(W C_t W) / D (1 = typical)
            'whitened_trace_pooled': float(torch.trace(W @ Ct @ W) / Ct.shape[0]),
            'whitened_trace_uniform': float(torch.trace(Wb @ Ct @ Wb) / Ct.shape[0]),
        }
    w = np.array([r['weight_pooled'] for r in rows.values()])
    res = {
        'tasks': rows,
        'T': len(F),
        'n_total': n,
        'weight_max_over_min': float(w.max() / w.min()),
        'weight_effective_tasks': float(1 / (w**2).sum()),
        'trace_pooled': float(torch.trace(C)),
        'cond_pooled_shrunk': ops.whitener(S, n)[1],
        'eig_top10_share': float(ev[-10:].sum() / ev.sum()),
        'rel_fro_uniform_vs_pooled_moment': float((Cb - C).norm() / C.norm()),
        'rel_fro_W_uniform_vs_pooled': float((Wb - W).norm() / W.norm()),
    }
    print(ds, {k: v for k, v in res.items() if k != 'tasks'}, flush=True)
    wj(OUT / f'SLOW_{ds}_{order}{seed}.json', res)


def classes():
    """Per-class final Q4T - V1 and Q4T - F4 pixel AP over the 9 locked CC-01 cells per dataset (re-tabulation)."""
    res = {}
    for ds in DSETS:
        acc = {}
        for o in 'abc':
            for s in (2711, 2712, 2713):
                me = json.loads((CC.OUT / f'METRICS_{ds}_{o}{s}.json').read_text())['cells']
                T = len(me)
                for t, v in me.items():
                    a = acc.setdefault(t, {'q4t': [], 'v1': [], 'f4': [], 'q4t_acq': [], 'q4t_fm': []})
                    a['q4t'].append(v['Q4T'][str(T - 1)]['ap'])
                    a['v1'].append(v['V1'][str(T - 1)]['ap'])
                    a['f4'].append(v['F4'][str(T - 1)]['ap'] if 'F4' in v else np.nan)
                    st = sorted(int(k) for k in v['Q4T'])
                    a['q4t_acq'].append(v['Q4T'][str(st[0])]['ap'])
                    a['q4t_fm'].append(max(v['Q4T'][str(l)]['ap'] for l in st) - v['Q4T'][str(T - 1)]['ap'])
        res[ds] = {
            t: {
                'q4t': float(np.mean(a['q4t'])),
                'd_v1': float(np.mean(a['q4t']) - np.mean(a['v1'])),
                'd_f4': float(np.mean(a['q4t']) - np.nanmean(a['f4'])) if not np.all(np.isnan(a['f4'])) else None,
                'acq_minus_final': float(np.mean(a['q4t_acq']) - np.mean(a['q4t'])),
                'fm': float(np.mean(a['q4t_fm'])),
            }
            for t, a in acc.items()
        }
        print(
            ds,
            {t.split('/')[1]: (round(r['q4t'], 3), round(r['d_v1'], 3), round(r['fm'], 3)) for t, r in res[ds].items()},
            flush=True,
        )
    wj(OUT / 'CLASSES_27cells.json', res)


if __name__ == '__main__':
    what = sys.argv[1]
    if what == 'memory':
        for d in sys.argv[2:] or DSETS:
            memory(d)
    elif what == 'slow':
        for d in sys.argv[2:] or DSETS:
            slow(d)
    elif what == 'classes':
        classes()


@torch.no_grad()
def mcrg(ds, order='a', seed=2711):
    """Normal-only: residual moment of each task's training tokens against the memory as actually stored after its
    write (dequantised int4 keys, after consolidation) vs the shipped moment against the task's own fp16 coreset."""
    F = fits(ds, order, seed)
    out = {}
    for storage_name in ('int4_triangular', 'fp16'):
        m = RigelCAD(RigelConfig(budget_mib=8, storage=storage_name, seed=seed))
        S0 = torch.zeros(768, 768, dtype=torch.float64)
        n0 = 0
        S1 = torch.zeros(768, 768, dtype=torch.float64, device='cuda')
        n1 = 0
        per = {}
        for t, f in F:
            m.write_task(TaskFit(f.keys16.cuda(), f.S, f.n, f.n_tokens), t)
            x = CC.train_x16(t)
            assert len(x) == f.n_tokens
            K = m.fast.keys.float()
            St = torch.zeros(768, 768, dtype=torch.float64, device='cuda')
            for i in range(0, len(x), 2048):
                q = x[i : i + 2048].float()
                j = ops.sqdist(q, K).argmin(1)
                r = q - K[j]
                St += (r.T @ r).double()
            S1 += St
            n1 += len(x)
            S0 += f.S
            n0 += f.n
            per[t] = {'trace_ratio_task': float(torch.trace(St).cpu() / len(x) / (torch.trace(f.S) / f.n))}
            del x
            torch.cuda.empty_cache()
        S1 = S1.cpu()
        C0, C1 = S0 / n0, S1 / n1
        dC = C1 - C0
        iso = torch.trace(dC) / 768 * torch.eye(768, dtype=torch.float64)
        W0, W1 = ops.whitener(S0, n0)[0], ops.whitener(S1, n1)[0]
        out[storage_name] = {
            'trace_ratio': float(torch.trace(C1) / torch.trace(C0)),
            'rel_fro_moment': float(dC.norm() / C0.norm()),
            'isotropic_share_of_change': float(1 - (dC - iso).norm() ** 2 / dC.norm() ** 2),
            'rel_fro_W': float((W1 - W0).norm() / W0.norm()),
            'per_task': per,
        }
        print(ds, storage_name, {k: v for k, v in out[storage_name].items() if k != 'per_task'}, flush=True)
    wj(OUT / f'MCRG_{ds}_{order}{seed}.json', out)


if __name__ == '__main__' and sys.argv[1] == 'mcrg':
    for d in sys.argv[2:] or DSETS:
        mcrg(d)
