# exps/khang/rigel_nl01/bench.py
"""RIGEL-NL-01 Phase 2 (focused) and Phase 3 (conditional full) downstream evaluation (SPEC.md §5.2-5.4).

python -B -m exps.khang.rigel_nl01.bench cell <ds> <order> <seed>   # GPU: one cell, writes METRICS_<ds>_<o><s>.json
python -B -m exps.khang.rigel_nl01.bench focused                    # a|2711 x 3 datasets, then the P2 gate
python -B -m exps.khang.rigel_nl01.bench full                       # remaining 24 cells (only if P2_GATE passed)
python -B -m exps.khang.rigel_nl01.bench final                      # P4 promotion gate over 27 cells
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from exps.khang.rigel_cc01 import run as CC
from exps.khang.rigel_nl01.dev import h
from exps.khang.rigel_nl01.sc import SCRigelCAD
from rigel_cad import RigelCAD, RigelConfig
from rigel_cad import data as DATA
from rigel_cad import metrics as M
from rigel_cad.model import TaskFit

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'results/rigel_cad/nl01/bench'
DSETS = ['mvtec', 'visa', 'mpdd']
CELLS = [(o, s) for o in 'abc' for s in (2711, 2712, 2713)]
BUDGET_BYTES = 8 * 2**20


def log(*a):
    s = time.strftime('%H:%M:%S') + ' ' + ' '.join(str(x) for x in a)
    print(s, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / 'bench.log', 'a') as f:
        f.write(s + '\n')


def wj(p, o):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(o, indent=1, default=float))


def locked(ds, o, s):
    return json.loads((CC.OUT / f'METRICS_{ds}_{o}{s}.json').read_text())['cells']


@torch.no_grad()
def cell(ds, o, s):
    CC.guard()
    primary = (o, s) == ('a', 2711)
    order = CC.order_of(ds, o)
    T = len(order)
    q4 = RigelConfig(budget_mib=8, storage='int4_triangular', seed=s)
    models = {'SC4': SCRigelCAD(q4, keep_history=True), 'Q4T': RigelCAD(q4, keep_history=primary)}
    if primary:
        models['SC16'] = SCRigelCAD(RigelConfig(budget_mib=8, storage='fp16', seed=s), keep_history=True)
    fast_equal, bytes_ok, wsec = [], [], {n: 0.0 for n in models}
    t0 = time.time()
    for l, t in enumerate(order):
        f = CC.fit_of(ds, t.split('/')[1], s)[0]
        fit = TaskFit(f.keys16.cuda(), f.S, f.n, f.n_tokens)
        x = CC.train_x16(t)
        for n, m in models.items():
            torch.cuda.synchronize()
            t1 = time.time()
            m.write_task_sc(fit, x, t) if n.startswith('SC') else m.write_task(fit, t)
            torch.cuda.synchronize()
            wsec[n] += time.time() - t1
        fast_equal.append(
            h(models['SC4'].fast.q, models['SC4'].fast.scale) == h(models['Q4T'].fast.q, models['Q4T'].fast.scale)
        )
        bytes_ok.append(all(m.persistent_bytes() <= BUDGET_BYTES for m in models.values()))
        del x, fit
        torch.cuda.empty_cache()
    log('WRITTEN', ds, o, s, 'fast==Q4T', all(fast_equal), 'bytes ok', all(bytes_ok), f'{time.time() - t0:.0f}s')
    scored = [n for n in models if n != 'Q4T' or primary]
    data_root = CC.G_().data_root(ds)
    cells = {n: {} for n in scored}
    for j, t in enumerate(order):
        c = t.split('/')[1]
        q, rows = CC.test_tokens(ds, c)
        q = q.reshape(-1, 768).cuda()
        _, test = DATA.category_split(ds, data_root, c)
        cat = M.Category(data_root, test)
        assert cat.rows == list(rows), (t, 'row order')
        for n in scored:
            m = models[n]
            grid = torch.stack([m.patch_energy_grid(q, m.state_at(l)) for l in range(j, T)])
            cells[n][t], _ = M.evaluate_category(cat, grid, list(range(j, T)), None)
        del q
        torch.cuda.empty_cache()
    L = locked(ds, o, s)
    parity = None
    if primary:
        parity = all(cells['Q4T'][t][l] == L[t]['Q4T'][str(l)] for t in order for l in cells['Q4T'][t])
    summ = {n: M.stream_summary(order, cells[n]) for n in scored}
    ref = {a: M.stream_summary(order, {t: {int(l): v for l, v in L[t][a].items()} for t in order}) for a in L[order[0]]}
    st = models['SC4']
    out = {
        'dataset': ds,
        'order_key': o,
        'seed': s,
        'order': order,
        'cells': cells,
        'summary': summ,
        'locked_reference_summary': ref,
        'q4t_package_parity_with_locked': parity,
        'fast_equal_sc4_q4t_every_stage': all(fast_equal),
        'bytes_within_budget_every_stage': all(bytes_ok),
        'persistent_bytes': {n: m.persistent_bytes() for n, m in models.items()},
        'write_seconds': wsec,
        'seconds': time.time() - t0,
        'final_state_sig_sc4': [h(st.fast.q, st.fast.scale), h(st.slow.S_tri), st.slow.n],
    }
    wj(OUT / f'METRICS_{ds}_{o}{s}.json', out)
    d = summ['SC4']['pixel_ap'] - ref['Q4T']['pixel_ap']
    log(
        'CELL',
        ds,
        o,
        s,
        'SC4 AP %.4f Q4T %.4f d %+.4f | AUROC %.4f vs %.4f | parity %s'
        % (
            summ['SC4']['pixel_ap'],
            ref['Q4T']['pixel_ap'],
            d,
            summ['SC4']['image_auroc'],
            ref['Q4T']['image_auroc'],
            parity,
        ),
    )


def deltas(ds, o, s):
    r = json.loads((OUT / f'METRICS_{ds}_{o}{s}.json').read_text())
    a, b = r['summary']['SC4'], r['locked_reference_summary']['Q4T']
    return {
        'dAP': a['pixel_ap'] - b['pixel_ap'],
        'dAUROC': a['image_auroc'] - b['image_auroc'],
        'dFM': a['forgetting_ap'] - b['forgetting_ap'],
        'dACQ': a['acquisition_ap'] - b['acquisition_ap'],
        'sc4_ap': a['pixel_ap'],
        'q4t_ap': b['pixel_ap'],
        'sc4_auroc': a['image_auroc'],
        'q4t_auroc': b['image_auroc'],
        'sc4_fm': a['forgetting_ap'],
        'q4t_fm': b['forgetting_ap'],
        'mech_ok': r['fast_equal_sc4_q4t_every_stage']
        and r['bytes_within_budget_every_stage']
        and r['q4t_package_parity_with_locked'] in (True, None),
    }


def focused_gate():
    """Registered P2 gate (SPEC.md §5.2), a|2711 only."""
    d = {ds: deltas(ds, 'a', 2711) for ds in DSETS}
    par = all(
        json.loads((OUT / f'METRICS_{ds}_a2711.json').read_text())['q4t_package_parity_with_locked'] for ds in DSETS
    )
    mech = all(v['mech_ok'] for v in d.values()) and par
    rule = {
        'a_pos_2of3': sum(v['dAP'] > 0 for v in d.values()) >= 2,
        'b_min_dAP_ge_-0.005': min(v['dAP'] for v in d.values()) >= -0.005,
        'c_min_dAUROC_ge_-0.005': min(v['dAUROC'] for v in d.values()) >= -0.005,
        'd_mean_dAP_ge_0.0025': float(np.mean([v['dAP'] for v in d.values()])) >= 0.0025,
    }
    mean = float(np.mean([v['dAP'] for v in d.values()]))
    if not mech:
        verdict = 'BLOCKED'
    elif all(rule.values()):
        verdict = 'P2_PASS'
    elif mean <= 0 or not rule['b_min_dAP_ge_-0.005'] or not rule['c_min_dAUROC_ge_-0.005']:
        verdict = 'NL_CANDIDATE_REJECTED'
    else:
        verdict = 'NL_CANDIDATE_INCONCLUSIVE'
    out = {'verdict': verdict, 'mechanical_ok': mech, 'rule': rule, 'mean_dAP': mean, 'per_dataset': d}
    wj(OUT / 'P2_GATE.json', out)
    log('P2 GATE', verdict, rule, {k: round(v['dAP'], 4) for k, v in d.items()})
    return verdict


def final_gate():
    """Registered P4 promotion gate (SPEC.md §5.4) over 3 datasets x 9 cells."""
    per = {ds: {f'{o}{s}': deltas(ds, o, s) for o, s in CELLS} for ds in DSETS}
    summ = {}
    for ds in DSETS:
        v = list(per[ds].values())
        arr = lambda k: np.array([x[k] for x in v])
        summ[ds] = {
            k: {
                'mean': float(arr(k).mean()),
                'std': float(arr(k).std(ddof=1)),
                'min': float(arr(k).min()),
                'max': float(arr(k).max()),
            }
            for k in ('dAP', 'dAUROC', 'dFM', 'dACQ')
        }
        summ[ds]['n_dAP_pos'] = int((arr('dAP') > 0).sum())
        summ[ds]['mean_dAP_drop_best_cell'] = float(np.sort(arr('dAP'))[:-1].mean())
        summ[ds]['sc4_ap_mean'] = float(arr('sc4_ap').mean())
        summ[ds]['q4t_ap_mean'] = float(arr('q4t_ap').mean())
    m = lambda k: float(np.mean([summ[ds][k]['mean'] for ds in DSETS]))
    rule = {
        'P4.4_mean_dAP_ge_0.005': m('dAP') >= 0.005,
        'P4.5_ge2_datasets_positive': sum(summ[ds]['dAP']['mean'] > 0 for ds in DSETS) >= 2,
        'P4.6_no_dataset_dAP_lt_-0.005': all(summ[ds]['dAP']['mean'] >= -0.005 for ds in DSETS),
        'P4.7_no_dataset_dAUROC_lt_-0.005': all(summ[ds]['dAUROC']['mean'] >= -0.005 for ds in DSETS),
        'P4.8_no_dataset_dFM_gt_0.005': all(summ[ds]['dFM']['mean'] <= 0.005 for ds in DSETS),
        'P4.9_mechanics': all(x['mech_ok'] for ds in DSETS for x in per[ds].values()),
        'P4.10a_7of9_on_ge2_datasets': sum(summ[ds]['n_dAP_pos'] >= 7 for ds in DSETS) >= 2,
        'P4.10b_mean_positive_without_best_cells': float(np.mean([summ[ds]['mean_dAP_drop_best_cell'] for ds in DSETS]))
        > 0,
    }
    if not rule['P4.9_mechanics']:
        verdict = 'BLOCKED'
    elif all(rule.values()):
        verdict = 'NL_CANDIDATE_SUPPORTED'
    elif m('dAP') <= 0 or not rule['P4.6_no_dataset_dAP_lt_-0.005'] or not rule['P4.7_no_dataset_dAUROC_lt_-0.005']:
        verdict = 'NL_CANDIDATE_REJECTED'
    else:
        verdict = 'NL_CANDIDATE_INCONCLUSIVE'
    out = {'verdict': verdict, 'rule': rule, 'mean_dAP_over_datasets': m('dAP'), 'summary': summ, 'per_cell': per}
    wj(OUT / 'P4_GATE.json', out)
    log('P4 GATE', verdict, rule, {ds: round(summ[ds]['dAP']['mean'], 4) for ds in DSETS})


if __name__ == '__main__':
    w = sys.argv[1]
    if w == 'cell':
        cell(sys.argv[2], sys.argv[3], int(sys.argv[4]))
    elif w == 'focused':
        for ds in DSETS:
            if not (OUT / f'METRICS_{ds}_a2711.json').exists():
                cell(ds, 'a', 2711)
        focused_gate()
    elif w == 'full':
        g = json.loads((OUT / 'P2_GATE.json').read_text())['verdict']
        if g != 'P2_PASS':
            raise SystemExit(f'STOP: P2 gate is {g}; full benchmark not eligible')
        for ds in ['mpdd', 'mvtec', 'visa']:
            for o, s in CELLS:
                if not (OUT / f'METRICS_{ds}_{o}{s}.json').exists():
                    cell(ds, o, s)
        final_gate()
    elif w == 'final':
        final_gate()
