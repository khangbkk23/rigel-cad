# exps/khang/rigel_fig_01/figures.py
"""RIGEL-FIG-01: qualitative figures for thesis chapters 5 and 6 (no new method, no new run of any stream).

python -B -m exps.khang.rigel_fig_01.figures all        # or: qual ad2 pipe white stage spectrum fail q4t
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import matplotlib

from utils.paths import CACHE_ROOT, MVTEC_AD2_ROOT

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib import colormaps
from PIL import Image

from exps.khang.rigel_q4t_int import verify as V
from rigel_cad import data as DATA
from rigel_cad import metrics as M
from rigel_cad import readout

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / 'results/rigel_cad/figures'
G3E = CACHE_ROOT / 'g3e_paper_01/cells'
AD2_ROOT = MVTEC_AD2_ROOT
AD2_CACHE = CACHE_ROOT / 'rigel_cad'
AD2_STATE = ROOT / 'results/rigel_cad/ad2/states/ad2.rigel'
AD2_RES = ROOT / 'results/rigel_cad/ad2/RESULTS_ad2.json'
DS_NAME = {'mvtec': 'MVTec AD', 'visa': 'VisA', 'mpdd': 'MPDD'}
DISP = 320  # longest side of a displayed panel (pixels)
TEXT_W = 6.3  # inches, thesis text width (16 cm)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7, 'axes.titlesize': 7, 'savefig.dpi': 300})
JET = colormaps['jet']


def log(*a):
    import time

    msg = time.strftime('%H:%M:%S') + ' ' + ' '.join(str(x) for x in a)
    print(msg, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / 'figures.log', 'a') as f:
        f.write(msg + '\n')


# ---------------------------------------------------------------------- data access
def order_of(ds):
    from exps.khang.nl03_multirate_01 import final as FN

    return FN.bench_order(ds, 'a')


def grid_path(ds, arm, c):
    tag = f'{ds}_a2711'
    if arm in ('E', 'F', 'U'):
        return V.LOCK_GRID / tag / arm / f'{c}.pt'
    if arm == 'Q4T':
        return V.CC_CACHE / 'grids' / tag / 'Q4T' / f'{c}.pt'
    if arm == 'B1':
        return G3E / f'A4_dinov2_{tag}' / 'B1' / f'{c}.pt'
    raise KeyError(arm)


_CAT = {}


def category(ds, c):
    if (ds, c) not in _CAT:
        root = V.G_().data_root(ds)
        _, test = DATA.category_split(ds, root, c)
        _CAT[(ds, c)] = (root, test, M.Category(root, test))
    return _CAT[(ds, c)]


class Scored:
    """One category, one arm, one stage: 392 maps, per-image AP, image scores, display range."""

    def __init__(self, ds, arm, c, stage=-1, grid=None):
        root, test, cat = category(ds, c)
        g = torch.load(grid_path(ds, arm, c), weights_only=False) if grid is None else grid
        assert list(g['rows']) == cat.rows, (ds, arm, c, 'row order')
        self.ds, self.arm, self.c, self.root, self.cat = ds, arm, c, root, cat
        self.full = g['grid']
        self.pos = g.get('pos')
        self.hi = float(self.full.max()) + 1e-12  # histogram range of the metric (shared by all stages)
        self.set_stage(stage)

    def set_stage(self, stage):
        self.stage = stage
        self.grid = self.full[stage]
        self.maps = readout.anomaly_maps(self.grid)
        self.img_score = readout.image_scores(self.maps)
        pos, tot = M.image_hists(self.maps, self.cat.hws, self.cat.masks, 0.0, self.hi)
        self.ap = M.binned_ap(pos.sum(0), tot.sum(0))
        self.img_ap = np.array([M.binned_ap(p, t) if y else np.nan for p, t, y in zip(pos, tot, self.cat.y)])
        y = self.cat.y.astype(bool)
        m = self.maps.numpy()
        self.vmin = float(np.median(m[~y])) if (~y).any() else float(m.min())
        self.vmax = float(np.percentile(m[y], 99.5))
        return self

    def pick(self, q):
        """Index of the defective image at quantile q of per-image AP (ascending)."""
        d = np.where(self.cat.y == 1)[0]
        d = d[np.argsort(self.img_ap[d], kind='stable')]
        return int(d[int(round(q * (len(d) - 1)))])

    def area(self, i):
        return float(self.cat.masks[i].mean())

    def visible(self, lo=0.003, hi=0.25):
        """Defective images whose defect covers 0.3-25 % of the image (visible at thesis print size)."""
        d = [int(i) for i in np.where(self.cat.y == 1)[0] if lo <= self.area(i) <= hi]
        return d or [int(i) for i in np.where(self.cat.y == 1)[0]]

    def clarity(self, i):
        """Visual contrast of one map: (mean inside the defect - vmin) / (99th percentile outside - vmin), on 392."""
        m = self.maps[i].numpy()
        gt = cv2.resize(self.cat.masks[i].astype(np.uint8), (392, 392), interpolation=cv2.INTER_NEAREST) > 0
        if not gt.any() or gt.all():
            return -np.inf
        return float((m[gt].mean() - self.vmin) / max(np.percentile(m[~gt], 99) - self.vmin, 1e-12))

    def pick_clear(self):
        """Illustrative choice (see ILLUS_RULE)."""
        return clear_pick(
            self.visible(0.005, 0.25), self.img_ap, [self.cat.masks[i] for i in range(len(self.cat.y))], self.clarity
        )

    def pick_normal(self):
        n = np.where(self.cat.y == 0)[0]
        n = n[np.argsort(self.img_score[n], kind='stable')]
        return int(n[len(n) // 2])


def locked_final_ap(ds, arm, c):
    order = order_of(ds)
    T, t = len(order), f'{ds}/{c}'
    tag = f'{ds}_a2711'
    if arm in ('E', 'F', 'U'):
        cells = json.loads((V.LOCK_MET / f'METRICS_{tag}.json').read_text())['cells']
        return cells[t][arm][str(T - 1)]['ap']
    if arm == 'Q4T':
        return json.loads((V.CC_RES / f'METRICS_{tag}.json').read_text())['cells'][t]['Q4T'][str(T - 1)]['ap']
    if arm == 'B1':
        p = ROOT / f'results/hope_cad/g3e_paper_01/cells/METRICS_A4_dinov2_{tag}.json'
        return json.loads(p.read_text())['cells'][t]['B1'][str(T - 1)]['ap']


def check(s: Scored):
    ref = locked_final_ap(s.ds, s.arm, s.c)
    assert abs(s.ap - ref) < 1e-6, (s.ds, s.arm, s.c, s.ap, ref)
    return ref


# ---------------------------------------------------------------------- drawing
def load_rgb(path):
    with Image.open(path) as im:
        return np.array(im.convert('RGB'))


def disp_size(hw):
    h, w = hw
    s = DISP / max(h, w)
    return max(1, round(w * s)), max(1, round(h * s))


def native_map(m392, hw):
    return readout.to_native_torch(m392, hw)


def panel_image(img, mask, size):
    im = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
    if mask is not None and mask.any():
        mk = cv2.resize(mask.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST)
        cs, _ = cv2.findContours(mk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        im = im.copy()
        cv2.drawContours(im, cs, -1, (0, 255, 0), 2)
    return im


def panel_overlay(img, nat_map, mask, vmin, vmax, size, alpha=0.5):
    im = cv2.resize(img, size, interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    m = cv2.resize(nat_map.astype(np.float32), size, interpolation=cv2.INTER_AREA)
    z = np.clip((m - vmin) / max(vmax - vmin, 1e-12), 0, 1)
    out = (1 - alpha) * im + alpha * JET(z)[..., :3]
    out = (np.clip(out, 0, 1) * 255).astype(np.uint8)
    return panel_image(out, mask, size)


def panel_heat(nat_map, vmin, vmax, size):
    m = cv2.resize(nat_map.astype(np.float32), size, interpolation=cv2.INTER_AREA)
    z = np.clip((m - vmin) / max(vmax - vmin, 1e-12), 0, 1)
    return (JET(z)[..., :3] * 255).astype(np.uint8)


def show(ax, im, title=None):
    ax.imshow(im)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_linewidth(0.4)
    if title:
        ax.set_title(title, pad=2)


def pretty(c):
    return c.replace('_', ' ')


def save(fig, name, meta):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f'{name}.png', bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)
    (OUT / f'{name}.json').write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    log('FIG', name)


def sample_panels(s: Scored, i):
    hw = s.cat.hws[i]
    img = load_rgb(s.root / s.cat.rows[i])
    mask = s.cat.masks[i] if s.cat.y[i] else None
    return img, native_map(s.maps[i], hw), mask, disp_size(hw)


def off_border(mask, margin=0.03):
    ys, xs = np.nonzero(mask)
    h, w = mask.shape
    return (
        ys.min() >= margin * h
        and ys.max() < (1 - margin) * h
        and xs.min() >= margin * w
        and xs.max() < (1 - margin) * w
    )


def clear_pick(visible, img_ap, masks, clarity):
    """Among visible defects not touching the image border, keep those whose per-image AP is at least
    max(0.5, 80th percentile of the category); return the one with the clearest map. Falls back step by step
    (border rule, then AP floor) when a category has no such image."""
    vis = [i for i in visible if off_border(masks[i])] or list(visible)
    aps = np.array([img_ap[i] for i in vis])
    thr = max(0.5, float(np.quantile(aps, 0.8)))
    cand = [i for i in vis if img_ap[i] >= thr] or [max(vis, key=lambda i: img_ap[i])]
    return max(cand, key=clarity)


ILLUS_RULE = (
    'illustrative (chosen for clarity, not representative): among defective images whose defect covers '
    '0.5-25 % of the image and does not touch the border, those with per-image AP >= max(0.5, 80th '
    'percentile of the category); of these, the map with the highest contrast (mean inside the defect / '
    '99th percentile outside, above the normal median). Representative P10/P50/P90 images are in the '
    'appendix figures'
)


def rank(s, i):
    d = np.where(s.cat.y == 1)[0]
    return f'{int((s.img_ap[d] <= s.img_ap[i]).sum())}/{len(d)}'


# ---------------------------------------------------------------------- F01-F03: localisation per dataset
def fig_qual(ds):
    order = order_of(ds)
    cats = [t.split('/')[1] for t in order]
    ncol = 3
    nrow = -(-len(cats) // ncol)
    fig, axs = plt.subplots(nrow, 2 * ncol, figsize=(TEXT_W, TEXT_W / (2 * ncol) * nrow * 1.18))
    axs = np.atleast_2d(axs)
    meta = {'dataset': ds, 'arm': 'E (FP16, 8 MiB), final stage', 'rule': ILLUS_RULE, 'panels': []}
    for k, c in enumerate(cats):
        s = Scored(ds, 'E', c)
        check(s)
        i = s.pick_clear()
        img, nat, mask, size = sample_panels(s, i)
        r, cc = divmod(k, ncol)
        show(axs[r, 2 * cc], panel_image(img, mask, size), pretty(c))
        show(axs[r, 2 * cc + 1], panel_overlay(img, nat, mask, s.vmin, s.vmax, size), f'AP ảnh {s.img_ap[i]:.2f}')
        meta['panels'].append(
            {
                'category': c,
                'image': s.cat.rows[i],
                'image_ap': float(s.img_ap[i]),
                'image_ap_rank_among_defective': rank(s, i),
                'clarity': s.clarity(i),
                'category_ap_final': s.ap,
                'vmin': s.vmin,
                'vmax': s.vmax,
            }
        )
    for k in range(len(cats), nrow * ncol):
        r, cc = divmod(k, ncol)
        axs[r, 2 * cc].axis('off')
        axs[r, 2 * cc + 1].axis('off')
    fig.subplots_adjust(wspace=0.04, hspace=0.22)
    save(fig, f'dinh_tinh_{ds}', meta)


def fig_qual_appendix(ds, per_page=8):
    order = order_of(ds)
    cats = [t.split('/')[1] for t in order]
    cols = [('P10', 0.1), ('P50', 0.5), ('P90', 0.9), ('Bình thường', None)]
    for page, a in enumerate(range(0, len(cats), per_page)):
        sub = cats[a : a + per_page]
        fig, axs = plt.subplots(len(sub), 4, figsize=(TEXT_W * 0.78, TEXT_W * 0.78 / 4 * len(sub) * 1.08))
        axs = np.atleast_2d(axs)
        meta = {
            'dataset': ds,
            'arm': 'E (FP16, 8 MiB), final stage',
            'rule': 'P10 / P50 / P90 of per-image AP over defective images; normal image at median image score',
            'rows': [],
        }
        for r, c in enumerate(sub):
            s = Scored(ds, 'E', c)
            check(s)
            row = {'category': c}
            for j, (name, q) in enumerate(cols):
                i = s.pick(q) if q is not None else s.pick_normal()
                img, nat, mask, size = sample_panels(s, i)
                t = f'{name}: AP {s.img_ap[i]:.2f}' if q is not None else name
                show(axs[r, j], panel_overlay(img, nat, mask, s.vmin, s.vmax, size), t)
                row[name] = {'image': s.cat.rows[i], 'image_ap': None if q is None else float(s.img_ap[i])}
            axs[r, 0].set_ylabel(pretty(c), fontsize=7)
            meta['rows'].append(row)
        fig.subplots_adjust(wspace=0.03, hspace=0.2)
        save(fig, f'dinh_tinh_{ds}_phuluc_{page + 1}', meta)


# ---------------------------------------------------------------------- F04: MVTec AD 2 with thresholds
def ad2_scored():
    from rigel_cad import RigelCAD
    from rigel_cad.pipeline import TokenStore

    res = json.loads(AD2_RES.read_text())
    model = RigelCAD.load(AD2_STATE)
    store = TokenStore('dinov2_vitb14_reg4', 'cuda', AD2_CACHE)
    out = {}
    for s in DATA.ad2_scenarios(AD2_ROOT):
        tp = DATA.ad2_files(AD2_ROOT, s, 'test_public')
        q = store.get(f'ad2/{s}_test_public', AD2_ROOT, tp)
        maps = readout.anomaly_maps(model.patch_energy_grid(q))
        hws = [M.native_hw(AD2_ROOT / r) for r in tp]
        masks = [M.native_mask(DATA.ad2_mask_of(AD2_ROOT, r), hw) for r, hw in zip(tp, hws)]
        theta = res['theta'][s]
        f1, acc, img_ap = M.SegF1(), M.ProAccumulator(), []
        hi = float(maps.max()) + 1e-12
        for m, hw, gt in zip(maps, hws, masks):
            nat = readout.to_native_cv2(m, hw)
            acc.add(nat.astype(np.float16), gt)
            f1.add(nat > theta, gt)
            if gt.any():
                b = np.clip((nat.ravel() / hi * M.AP_BINS).astype(np.int64), 0, M.AP_BINS - 1)
                img_ap.append(
                    M.binned_ap(
                        np.bincount(b, weights=gt.ravel().astype(np.float64), minlength=M.AP_BINS),
                        np.bincount(b, minlength=M.AP_BINS),
                    )
                )
            else:
                img_ap.append(np.nan)
        ref = res['test_public']['per_scenario'][s][str(len(res['scenarios']) - 1)]
        chk = {'seg_f1': (f1.value(), ref['seg_f1']), 'au_pro_0.05': (acc.au_pro(0.05), ref['au_pro_0.05'])}
        for k, (a, b) in chk.items():
            assert abs(a - b) < 1e-6, (s, k, a, b)
        out[s] = {
            'rows': tp,
            'maps': maps,
            'hws': hws,
            'masks': masks,
            'theta': theta,
            'img_ap': np.array(img_ap),
            'check': chk,
        }
        log('AD2', s, {k: (round(a, 4), round(b, 4)) for k, (a, b) in chk.items()})
    return out


def fig_ad2():
    data = ad2_scored()
    scens = list(data)
    fig, axs = plt.subplots(4, 6, figsize=(TEXT_W, TEXT_W / 6 * 4 * 1.25))
    meta = {
        'arm': 'RIGEL-CAD FP16, final state, test_public',
        'rule': ILLUS_RULE,
        'threshold': 'validation mean + 3 std at the scenario stage (RESULTS_ad2.json theta)',
        'panels': [],
    }
    for k, s in enumerate(scens):
        d = data[s]
        bad = np.where(~np.isnan(d['img_ap']))[0]
        normal = np.array([j for j in range(len(d['rows'])) if not d['masks'][j].any()])
        mm = d['maps'].numpy()
        vmin = float(np.median(mm[normal]))

        def clar(j):
            gt = cv2.resize(d['masks'][j].astype(np.uint8), (392, 392), interpolation=cv2.INTER_NEAREST) > 0
            if not gt.any() or gt.all():
                return -np.inf
            return (mm[j][gt].mean() - vmin) / max(np.percentile(mm[j][~gt], 99) - vmin, 1e-12)

        vis = [int(j) for j in bad if 0.005 <= d['masks'][j].mean() <= 0.25] or [int(j) for j in bad]
        i = clear_pick(vis, d['img_ap'], d['masks'], clar)
        hw, gt = d['hws'][i], d['masks'][i]
        img = load_rgb(AD2_ROOT / d['rows'][i])
        nat = readout.to_native_cv2(d['maps'][i], hw)
        vmax = float(np.percentile(mm[bad], 99.5))
        size = disp_size(hw)
        pred = nat > d['theta']
        col = np.zeros((*hw, 3), np.uint8)
        col[pred & gt] = (0, 200, 0)
        col[pred & ~gt] = (230, 40, 40)
        col[~pred & gt] = (40, 90, 255)
        col = cv2.resize(col, size, interpolation=cv2.INTER_NEAREST)
        base = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
        seg = np.where(
            col.any(-1, keepdims=True), (0.35 * base + 0.65 * col).astype(np.uint8), (0.6 * base).astype(np.uint8)
        )
        r, c = divmod(k, 2)
        show(axs[r, 3 * c], panel_image(img, gt, size), pretty(s))
        show(axs[r, 3 * c + 1], panel_overlay(img, nat, gt, vmin, vmax, size), f'AP ảnh {d["img_ap"][i]:.2f}')
        show(axs[r, 3 * c + 2], seg, f'SegF1 cảnh {d["check"]["seg_f1"][0]:.2f}')
        meta['panels'].append(
            {
                'scenario': s,
                'image': d['rows'][i],
                'image_ap': float(d['img_ap'][i]),
                'theta': d['theta'],
                'scenario_seg_f1': d['check']['seg_f1'][0],
                'scenario_au_pro_0.05': d['check']['au_pro_0.05'][0],
            }
        )
    fig.subplots_adjust(wspace=0.04, hspace=0.25)
    meta['legend'] = 'third panel: green = true positive, red = false positive, blue = false negative pixels'
    save(fig, 'dinh_tinh_ad2', meta)
    return data


# ---------------------------------------------------------------------- F05: read-out pipeline on one image
def fig_pipe(ds='mvtec'):
    order = order_of(ds)
    cats = [t.split('/')[1] for t in order]
    best = None
    for cc in cats:  # clearest example of the dataset: defect 1-10 % of the image
        sc = Scored(ds, 'E', cc)
        check(sc)
        for j in sc.visible(0.01, 0.10):
            if sc.img_ap[j] >= 0.5 and (best is None or sc.clarity(j) > best[0].clarity(best[1])):
                best = (sc, j)
    s, i = best
    c = s.c
    hw = s.cat.hws[i]
    img = load_rgb(s.root / s.cat.rows[i])
    g = s.grid[i][None].float()
    up = torch.nn.functional.interpolate(g[:, None], size=(392, 392), mode='bilinear', align_corners=False)
    m = readout.anomaly_maps(s.grid[i : i + 1])[0]
    lo, hi = float(g.min()), float(g.max())
    fig, axs = plt.subplots(1, 5, figsize=(TEXT_W, TEXT_W / 5 * 1.25))
    show(axs[0], cv2.resize(img, (392, 392), interpolation=cv2.INTER_AREA), '(a) Ảnh đầu vào\n392×392')
    show(
        axs[1],
        (JET(np.clip((g[0].numpy() - lo) / (hi - lo), 0, 1))[..., :3] * 255).astype(np.uint8),
        '(b) Năng lượng\n28×28 patch',
    )
    show(
        axs[2],
        (JET(np.clip((up[0, 0].numpy() - lo) / (hi - lo), 0, 1))[..., :3] * 255).astype(np.uint8),
        '(c) Nội suy song\ntuyến tính 392×392',
    )
    show(
        axs[3],
        (JET(np.clip((m.numpy() - lo) / (hi - lo), 0, 1))[..., :3] * 255).astype(np.uint8),
        '(d) Lọc Gaussian\nσ = 4',
    )
    nat = native_map(m, hw)
    show(
        axs[4],
        panel_overlay(img, nat, s.cat.masks[i], s.vmin, s.vmax, disp_size(hw)),
        '(e) Kích thước gốc,\nviền xanh: mặt nạ lỗi',
    )
    fig.subplots_adjust(wspace=0.05)
    save(
        fig,
        'quy_trinh_readout',
        {
            'dataset': ds,
            'category': c,
            'image': s.cat.rows[i],
            'image_ap': float(s.img_ap[i]),
            'image_score': float(s.img_score[i]),
            'rule': 'illustrative: highest-contrast map among MVTec AD defects covering 1-10 % of the image with per-image AP >= 0.5',
            'colour_b_c_d': 'one scale [min, max] of the 28x28 energies',
        },
    )


# ---------------------------------------------------------------------- comparisons (F06, F15)
def compare(name, arms, labels, choose, title_rule):
    rows, meta = [], {'arms': arms, 'rule': title_rule, 'rows': []}
    for ds in ('mvtec', 'visa', 'mpdd'):
        cats = [t.split('/')[1] for t in order_of(ds)]
        d = {c: locked_final_ap(ds, arms[1], c) - locked_final_ap(ds, arms[0], c) for c in cats}
        for c, why in choose(d):
            rows.append((ds, c, why, d[c]))
    fig, axs = plt.subplots(len(rows), 3, figsize=(TEXT_W * 0.7, TEXT_W * 0.7 / 3 * len(rows) * 1.12))
    for r, (ds, c, why, dap) in enumerate(rows):
        sa, sb = Scored(ds, arms[0], c), Scored(ds, arms[1], c)
        check(sa)
        check(sb)
        cand = [j for j in sb.visible(0.005, 0.10) if max(sa.img_ap[j], sb.img_ap[j]) >= 0.5] or sb.visible()
        sign = 1 if dap >= 0 else -1  # show the direction of the category-level difference
        win = sb if sign > 0 else sa
        clear = [j for j in cand if sign * (sb.img_ap[j] - sa.img_ap[j]) >= 0.1]
        i = max(clear, key=win.clarity) if clear else max(cand, key=lambda j: sign * (sb.img_ap[j] - sa.img_ap[j]))
        img = load_rgb(sa.root / sa.cat.rows[i])
        hw, mask = sa.cat.hws[i], sa.cat.masks[i]
        size = disp_size(hw)
        show(axs[r, 0], panel_image(img, mask, size), f'{DS_NAME[ds]} / {pretty(c)}' if r == 0 or True else None)
        for j, s in ((1, sa), (2, sb)):
            show(
                axs[r, j],
                panel_overlay(img, native_map(s.maps[i], hw), mask, s.vmin, s.vmax, size),
                f'{labels[j - 1]}: AP ảnh {s.img_ap[i]:.2f}',
            )
        meta['rows'].append(
            {
                'dataset': ds,
                'category': c,
                'chosen_as': why,
                'category_delta_ap': dap,
                'image': sa.cat.rows[i],
                'image_ap': {arms[0]: float(sa.img_ap[i]), arms[1]: float(sb.img_ap[i])},
                'category_ap': {arms[0]: sa.ap, arms[1]: sb.ap},
            }
        )
    fig.subplots_adjust(wspace=0.04, hspace=0.3)
    save(fig, name, meta)


def fig_white():
    def choose(d):
        r = sorted(d, key=d.get)
        return [(r[-1], 'largest whitening gain'), (r[len(r) // 2], 'median whitening gain')]

    compare(
        'whitening',
        ('B1', 'E'),
        ('Euclid', 'Whitening'),
        choose,
        'per dataset: category with the largest and the median final-AP gain of whitening (E - B1, same keys); '
        'image (illustrative) = among visible defects (0.5-10 %) whose per-image AP differs by >= 0.1 in the '
        'direction of the category difference, the clearest map of the better arm',
    )


def fig_q4t():
    def choose(d):
        r = sorted(d, key=d.get)
        return [(r[-1], 'largest Q4T gain'), (r[0], 'largest Q4T loss')]

    compare(
        'q4t_dinh_tinh',
        ('E', 'Q4T'),
        ('FP16', 'Q4T'),
        choose,
        'per dataset: category with the largest gain and the largest loss of Q4T over FP16 at 8 MiB (final AP); '
        'image (illustrative) = among visible defects (0.5-10 %) whose per-image AP differs by >= 0.1 in the '
        'direction of the category difference, the clearest map of the better arm',
    )


# ---------------------------------------------------------------------- F08: same image across stages
def fig_stage():
    rows, meta = (
        [],
        {
            'arm': 'E (FP16, 8 MiB)',
            'rule': 'per dataset: task with the largest pixel FM (max over stages '
            'before the last minus final); image (illustrative) = visible '
            'defect with AP >= 0.5 at acquisition and the largest drop to '
            'the final stage; one colour scale per row',
            'rows': [],
        },
    )
    for ds in ('mvtec', 'visa', 'mpdd'):
        order = order_of(ds)
        T = len(order)
        cells = json.loads((V.LOCK_MET / f'METRICS_{ds}_a2711.json').read_text())['cells']
        fm = {}
        for j, t in enumerate(order[:-1]):
            e = cells[t]['E']
            fm[t] = max(e[str(l)]['ap'] for l in range(j, T - 1)) - e[str(T - 1)]['ap']
        t = max(fm, key=fm.get)
        rows.append((ds, t.split('/')[1], fm[t]))
    fig, axs = plt.subplots(len(rows), 4, figsize=(TEXT_W, TEXT_W / 4 * len(rows) * 1.0))
    for r, (ds, c, fmv) in enumerate(rows):
        s = Scored(ds, 'E', c, stage=0)
        n = s.full.shape[0]
        T = len(order_of(ds))
        stages = [0, (n - 1) // 2, n - 1]  # grid rows: acquisition .. final
        per = [Scored(ds, 'E', c, stage=st) for st in stages]
        cand = [j for j in s.visible() if per[0].img_ap[j] >= 0.5] or s.visible()
        i = max(cand, key=lambda j: per[0].img_ap[j] - per[-1].img_ap[j])  # illustrative: clearest drop
        hw, mask = s.cat.hws[i], s.cat.masks[i]
        img = load_rgb(s.root / s.cat.rows[i])
        size = disp_size(hw)
        vmin = min(p.vmin for p in per)
        vmax = max(p.vmax for p in per)
        check(per[-1])
        show(axs[r, 0], panel_image(img, mask, size), 'Ảnh + mặt nạ' if r == 0 else None)
        axs[r, 0].set_ylabel(f'{DS_NAME[ds]}\n{pretty(c)}', fontsize=7)
        names = ['Ngay sau khi học', 'Giữa chuỗi', 'Cuối chuỗi']
        for j, (st, p) in enumerate(zip(stages, per)):
            show(
                axs[r, j + 1],
                panel_overlay(img, native_map(p.maps[i], hw), mask, vmin, vmax, size),
                (names[j] + '\n' if r == 0 else '') + f'{s.pos + st + 1}/{T} tác vụ · AP {p.img_ap[i]:.2f}',
            )
        meta['rows'].append(
            {
                'dataset': ds,
                'category': c,
                'pixel_fm': fmv,
                'image': s.cat.rows[i],
                'stages_task_count': [s.pos + st + 1 for st in stages],
                'image_ap': [float(p.img_ap[i]) for p in per],
                'category_ap': [p.ap for p in per],
            }
        )
    fig.subplots_adjust(wspace=0.04, hspace=0.42)
    save(fig, 'dien_bien', meta)


# ---------------------------------------------------------------------- F13: residual spectrum and energy separation
def fig_spectrum():
    from rigel_cad.config import SHRINK

    fig, axs = plt.subplots(1, 2, figsize=(TEXT_W, TEXT_W * 0.36))
    meta = {'spectrum': {}, 'separation': {}}
    colors = {'mvtec': '#1f77b4', 'visa': '#d62728', 'mpdd': '#2ca02c'}
    for ds in ('mvtec', 'visa', 'mpdd'):
        st = torch.load(ROOT / f'results/rigel_cad/bench/states/{ds}_E.rigel', weights_only=True)
        C = st['S'].double() / float(st['n'])
        w = torch.linalg.eigvalsh(C).flip(0).numpy()
        ws = (1 - SHRINK) * w + SHRINK * w.mean()
        x = np.arange(1, len(w) + 1)
        axs[0].loglog(x, w / w.sum(), color=colors[ds], lw=1.2, label=f'{DS_NAME[ds]}: phần dư')
        axs[0].loglog(x, ws / ws.sum(), color=colors[ds], lw=0.9, ls='--', label=f'{DS_NAME[ds]}: sau co rút')
        meta['spectrum'][ds] = {
            'top10_share': float(w[:10].sum() / w.sum()),
            'cond_raw': float(w[0] / w[-1]),
            'cond_shrunk': float(ws[0] / ws[-1]),
        }
    axs[0].set_xlabel('Thứ tự trị riêng')
    axs[0].set_ylabel('Tỷ lệ trên tổng phương sai')
    axs[0].legend(fontsize=5.5, ncol=1, frameon=False)
    axs[0].set_title('(a) Phổ trị riêng của S/n')
    # (b) separation: per category, pixel energies standardised by the normal-image pixels of that category
    bins = np.linspace(-3, 16, 153)  # values beyond the range are counted in the edge bins
    for arm, ls in (('B1', '--'), ('E', '-')):
        zn_all, za_all = [], []
        for ds in ('mvtec', 'visa', 'mpdd'):
            for t in order_of(ds):
                s = Scored(ds, arm, t.split('/')[1])
                m = s.maps.numpy()
                y = s.cat.y.astype(bool)
                nm = m[~y].ravel()
                mu, sd = nm.mean(), nm.std()
                za = []
                for k in np.where(y)[0]:
                    gt = cv2.resize(s.cat.masks[k].astype(np.uint8), (392, 392), interpolation=cv2.INTER_NEAREST) > 0
                    za.append((m[k][gt] - mu) / sd)
                rng = np.random.default_rng(0)
                zn_all.append(rng.choice((nm - mu) / sd, size=min(len(nm), 200_000), replace=False))
                za_all.append(np.concatenate(za) if za else np.zeros(0))
        zn = np.clip(np.concatenate(zn_all), bins[0], bins[-1] - 1e-6)
        za = np.clip(np.concatenate(za_all), bins[0], bins[-1] - 1e-6)
        lab = 'Euclid (không whitening)' if arm == 'B1' else 'Whitening (RIGEL-CAD)'
        axs[1].hist(
            zn, bins=bins, density=True, histtype='step', color='0.4', ls=ls, lw=1, label=f'Điểm ảnh bình thường, {lab}'
        )
        axs[1].hist(
            za, bins=bins, density=True, histtype='step', color='#d62728', ls=ls, lw=1, label=f'Điểm ảnh lỗi, {lab}'
        )
        meta['separation'][arm] = {
            'median_z_anomalous': float(np.median(za)),
            'share_anomalous_above_3sd': float((za > 3).mean()),
            'share_normal_above_3sd': float((zn > 3).mean()),
        }
    axs[1].set_yscale('log')
    axs[1].set_xlabel('Năng lượng chuẩn hóa theo điểm ảnh bình thường của nhóm (z)')
    axs[1].set_ylabel('Mật độ')
    axs[1].legend(fontsize=5, frameon=False, loc='upper right')
    axs[1].set_ylim(1e-6, 3)
    axs[1].set_title('(b) Phân bố năng lượng, gộp ba bộ dữ liệu')
    fig.tight_layout()
    meta['note'] = (
        'S, n from the saved 8 MiB FP16 states; (b) uses the final-stage 392x392 maps of every category, '
        'masks resized by nearest neighbour; normal pixels from normal test images, subsampled to 200k '
        'per category'
    )
    save(fig, 'pho_tri_rieng', meta)


# ---------------------------------------------------------------------- F14: failure cases
def fig_fail():
    rows = []
    for ds in ('mvtec', 'visa', 'mpdd'):
        cats = [t.split('/')[1] for t in order_of(ds)]
        aps = {c: locked_final_ap(ds, 'E', c) for c in cats}
        rows += [(ds, c) for c in sorted(cats, key=aps.get)[:2]]
    fig, axs = plt.subplots(len(rows), 3, figsize=(TEXT_W * 0.62, TEXT_W * 0.62 / 3 * len(rows) * 1.1))
    meta = {
        'arm': 'E (FP16, 8 MiB), final stage',
        'rule': 'per dataset: the two categories with the lowest final AP; among defective images whose defect '
        'covers 0.3-25 % of the image, the P10 (hard) and P50 per-image AP',
        'rows': [],
    }
    for r, (ds, c) in enumerate(rows):
        s = Scored(ds, 'E', c)
        check(s)
        vis = sorted(s.visible(), key=lambda i: s.img_ap[i])
        i10, i50 = vis[int(round(0.1 * (len(vis) - 1)))], vis[int(round(0.5 * (len(vis) - 1)))]
        img, nat, mask, size = sample_panels(s, i10)
        show(axs[r, 0], panel_image(img, mask, size), 'Ảnh + mặt nạ' if r == 0 else None)
        axs[r, 0].set_ylabel(f'{DS_NAME[ds]}\n{pretty(c)}\nAP nhóm {s.ap:.2f}', fontsize=6.5)
        show(axs[r, 1], panel_overlay(img, nat, mask, s.vmin, s.vmax, size), f'Khó (P10): AP {s.img_ap[i10]:.2f}')
        img, nat, mask, size = sample_panels(s, i50)
        show(axs[r, 2], panel_overlay(img, nat, mask, s.vmin, s.vmax, size), f'Trung vị (P50): AP {s.img_ap[i50]:.2f}')
        meta['rows'].append(
            {
                'dataset': ds,
                'category': c,
                'category_ap': s.ap,
                'P10': s.cat.rows[i10],
                'P10_ap': float(s.img_ap[i10]),
                'P50': s.cat.rows[i50],
                'P50_ap': float(s.img_ap[i50]),
            }
        )
    fig.subplots_adjust(wspace=0.04, hspace=0.28)
    save(fig, 'that_bai', meta)


# ---------------------------------------------------------------------- F08 (v2): same image, FP16 vs Q4T across stages
def fig_stage_q4t(cats=(('mvtec', 'capsule'), ('visa', 'fryum'))):
    """Same test image under FP16 and Q4T at acquisition / middle / final. Categories: the largest-FM task of
    MVTec AD and VisA under FP16 (fig_stage rule). Image (illustrative): visible defect with AP >= 0.5 at acquisition
    under FP16 and the largest FP16 drop to the final stage; the same image is shown for Q4T."""
    rows, meta = [], {'rule': fig_stage_q4t.__doc__, 'rows': []}
    fig, axs = plt.subplots(2 * len(cats), 4, figsize=(TEXT_W, TEXT_W / 4 * 2 * len(cats) * 0.98))
    names = ['Ngay sau khi học', 'Giữa chuỗi', 'Cuối chuỗi']
    r = 0
    for ds, c in cats:
        T = len(order_of(ds))
        base = Scored(ds, 'E', c, stage=0)
        n = base.full.shape[0]
        stages = [0, (n - 1) // 2, n - 1]
        perE = [Scored(ds, 'E', c, stage=st) for st in stages]
        perQ = [Scored(ds, 'Q4T', c, stage=st) for st in stages]
        check(perE[-1])
        check(perQ[-1])
        cand = [j for j in base.visible() if perE[0].img_ap[j] >= 0.5] or base.visible()
        i = max(cand, key=lambda j: perE[0].img_ap[j] - perE[-1].img_ap[j])
        hw, mask = base.cat.hws[i], base.cat.masks[i]
        img = load_rgb(base.root / base.cat.rows[i])
        size = disp_size(hw)
        rec = {
            'dataset': ds,
            'category': c,
            'image': base.cat.rows[i],
            'stages_task_count': [base.pos + st + 1 for st in stages],
        }
        for arm, per in (('FP16', perE), ('Q4T', perQ)):
            vmin, vmax = min(p.vmin for p in per), max(p.vmax for p in per)
            show(axs[r, 0], panel_image(img, mask, size), 'Ảnh + mặt nạ' if r == 0 else None)
            axs[r, 0].set_ylabel(f'{DS_NAME[ds]} / {pretty(c)}\n{arm}', fontsize=7)
            for j, (st, p) in enumerate(zip(stages, per)):
                show(
                    axs[r, j + 1],
                    panel_overlay(img, native_map(p.maps[i], hw), mask, vmin, vmax, size),
                    (names[j] + '\n' if r == 0 else '') + f'{base.pos + st + 1}/{T} tác vụ · AP {p.img_ap[i]:.2f}',
                )
            rec[arm] = {'image_ap': [float(p.img_ap[i]) for p in per], 'category_ap': [p.ap for p in per]}
            r += 1
        meta['rows'].append(rec)
    fig.subplots_adjust(wspace=0.04, hspace=0.32)
    save(fig, 'dien_bien', meta)


FIGS = {
    'qualmain': lambda: [fig_qual(ds) for ds in ('mvtec', 'visa', 'mpdd')],
    'qual': lambda: [f(ds) for ds in ('mvtec', 'visa', 'mpdd') for f in (fig_qual, fig_qual_appendix)],
    'ad2': fig_ad2,
    'pipe': fig_pipe,
    'white': fig_white,
    'stage': fig_stage,
    'spectrum': fig_spectrum,
    'fail': fig_fail,
    'q4t': fig_q4t,
    'stageq4t': fig_stage_q4t,
}

if __name__ == '__main__':
    V.guard()
    names = list(FIGS) if sys.argv[1] == 'all' else sys.argv[1:]
    for n in names:
        FIGS[n]()
