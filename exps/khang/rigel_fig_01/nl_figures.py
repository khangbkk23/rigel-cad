# exps/khang/rigel_fig_01/nl_figures.py
"""Additional thesis plots. Read only existing stage-level summaries, no models or test images.
From repository root: MPLCONFIGDIR=/tmp/rigel-mpl python3 -B exps/khang/rigel_fig_01/nl_figures.py
"""

import json
from hashlib import sha256
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

OUT = Path('results/rigel_cad/figures')
BASE = Path('results/hope_cad')
LONG = Path('results/rigel_cad/rep01/long')
DS = {'mvtec': 'MVTec AD', 'visa': 'VisA', 'mpdd': 'MPDD'}
INK, TEAL, BLUE, ORANGE, GRAY = '#18334b', '#007769', '#3659a3', '#bf511d', '#64778a'
WIDTH = 16 / 2.54
plt.rcParams.update(
    {
        'font.size': 8,
        'axes.titlesize': 9,
        'axes.titleweight': 'bold',
        'text.color': INK,
        'axes.labelcolor': INK,
        'xtick.color': INK,
        'ytick.color': INK,
        'xtick.labelsize': 7,
        'ytick.labelsize': 7,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.spines.left': False,
        'axes.spines.bottom': False,
        'axes.axisbelow': True,
        'grid.color': '#dbe3ea',
        'grid.linewidth': 0.55,
        'xtick.major.size': 0,
        'ytick.major.size': 0,
        'pdf.fonttype': 42,
    }
)
SOURCES = {}


def read(path):
    raw = path.read_bytes()
    SOURCES[str(path)] = sha256(raw).hexdigest()
    return json.loads(raw)


def save(fig, name, data):
    for ext in ('png', 'pdf'):
        fig.savefig(OUT / f'{name}.{ext}', dpi=300, facecolor='white')
    plt.close(fig)
    rec = dict(seed=2711, sources_sha256=SOURCES, data=data)
    (OUT / f'{name}.json').write_text(json.dumps(rec, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    print(name)


def num(x):
    return f'{x:.2f}'.replace('.', ',')


def summary(series):
    old = [v for v in series if len(v) > 1]
    return {
        'pixel_ap': np.mean([v[-1] for v in series]),
        'acquisition_ap': np.mean([v[0] for v in series]),
        'forgetting_ap': np.mean([max(v[:-1]) - v[-1] for v in old]),
        'old_drop': np.mean([v[0] - v[-1] for v in old]),
    }


def sequence(record, key, i, n):
    assert set(map(int, record[key])) == set(range(i, n))
    return [record[key][str(j)]['ap'] for j in range(i, n)]


def short_data():
    ref = read(BASE / 'g3e_paper_01/RESULTS.json')['A4']
    data, contrasts = {}, {}
    for ds in DS:
        e = read(BASE / f'nl03_multirate_01/bench/METRICS_{ds}_a2711.json')['cells']
        other = read(BASE / f'g3e_paper_01/cells/METRICS_A4_dinov2_{ds}_a2711.json')['cells']
        assert e.keys() == other.keys()
        tasks = sorted(e, key=lambda t: -len(e[t]['E']))
        n = len(tasks)
        data[ds] = dict(order=tasks, arms={})
        for arm in ('B1', 'E4', 'E'):
            src = e if arm == 'E' else other
            series = [sequence(src[t], arm, i, n) for i, t in enumerate(tasks)]
            stats = summary(series)
            for field, col in [('pixel_ap', 'pixel_ap'), ('acquisition_ap', 'acq_ap'), ('forgetting_ap', 'fm')]:
                assert abs(stats[field] - ref[ds][arm][col]) < 1e-9
            stats['V_pp'] = [100 * np.mean(np.abs(np.diff(v))) for v in series[:-1]]
            stats['mean_V_pp'] = np.mean(stats['V_pp'])
            stats['ap'] = series
            data[ds]['arms'][arm] = stats
        contrasts[ds] = {}
        for arm in ('F', 'B1', 'E4', 'G'):
            r = ref[ds][arm]['E_minus_ap']
            assert abs(ref[ds]['E']['pixel_ap'] - ref[ds][arm]['pixel_ap'] - r['delta']) < 1e-9
            contrasts[ds][arm] = r
    return data, contrasts


def stability(data):
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.76), sharey=True)
    fig.subplots_adjust(left=0.095, right=0.99, bottom=0.16, top=0.83, wspace=0.15)
    for ax, (ds, label) in zip(axes, DS.items()):
        arms = data[ds]['arms']
        vals = np.array([arms[a]['V_pp'] for a in ['B1', 'E4', 'E']])
        n = vals.shape[1]
        print(ds, 'V', vals.mean(1).round(4), 'E < E4', sum(vals[2] < vals[1]), '/', n)
        ax.set_title(f'{label}  ·  {n} tác vụ cũ', pad=9)
        ax.grid(axis='y')
        for i, col in enumerate((GRAY, ORANGE, TEAL)):
            x = i + np.linspace(-0.21, 0.21, n)
            ax.scatter(x, vals[i], s=13, color=col, alpha=0.52, edgecolors='none')
            v = vals[i].mean()
            ax.plot([i - 0.27, i + 0.27], [v, v], lw=2, c=col)
            ax.text(
                i,
                -0.14,
                f'{v:.3f}'.replace('.', ','),
                color=col,
                ha='center',
                transform=ax.get_xaxis_transform(),
                fontweight='bold',
                fontsize=8,
            )
        ax.set_xticks(range(3), ['B1', 'E4', 'E'])
        ax.set_xlim(-0.5, 2.5)
    axes[0].set_ylim(bottom=0)
    axes[0].set_ylabel('Dao động Pixel AP (điểm %)')
    save(fig, 'F16_dao_dong', data)


def matrix(data):
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 3.17), gridspec_kw={'width_ratios': [15, 12, 6]})
    fig.subplots_adjust(left=0.063, right=0.98, top=0.87, bottom=0.30, wspace=0.23)
    cmap = LinearSegmentedColormap.from_list('diff', [ORANGE, '#ffffff', TEAL])
    cmap.set_bad('#d9dfe7')
    diffs = {}
    for ax, (ds, label) in zip(axes, DS.items()):
        d = data[ds]
        n = len(d['order'])
        m = np.full((n, n), np.nan)
        for i, (e, local) in enumerate(zip(d['arms']['E']['ap'], d['arms']['E4']['ap'])):
            m[i, i:] = (np.array(e) - local) * 100
        diffs[ds] = {'tasks': d['order'], 'E_minus_E4_pp': [v[i:].tolist() for i, v in enumerate(m)]}
        print(ds, 'matrix min/max', round(np.nanmin(m), 3), round(np.nanmax(m), 3))
        im = ax.imshow(m, cmap=cmap, vmin=-10, vmax=10, aspect='auto', interpolation='nearest')
        ax.set_title(label)
        ticks = sorted(set([0, *range(2, n, 3), n - 1]))
        ax.set_xticks(ticks, np.array(ticks) + 1)
        ax.set_yticks(ticks, np.array(ticks) + 1)
        ax.set_xticks(np.arange(n + 1) - 0.5, minor=True)
        ax.set_yticks(np.arange(n + 1) - 0.5, minor=True)
        ax.tick_params(which='minor', length=0)
        ax.set_axisbelow(False)
        ax.grid(which='minor', color='white', linewidth=0.45)
    axes[0].set_ylabel('Tác vụ')
    fig.text(0.52, 0.187, 'Chặng học', ha='center')
    cb = fig.colorbar(im, cax=fig.add_axes([0.24, 0.098, 0.54, 0.033]), orientation='horizontal', extend='both')
    cb.set_ticks([-10, -5, 0, 5, 10])
    fig.text(0.51, 0.005, 'Chênh lệch Pixel AP giữa E và E4 (điểm %)', ha='center', va='bottom')
    save(fig, 'F07b_chenh_lech', diffs)


def forest(contrasts):
    fig, ax = plt.subplots(figsize=(WIDTH, 3.48))
    fig.subplots_adjust(left=0.34, right=0.975, top=0.86, bottom=0.15)
    ax.axvline(0, c=INK, lw=0.9)
    ax.grid(axis='x')
    for i, (ds, label) in enumerate(DS.items()):
        color = [BLUE, TEAL, ORANGE][i]
        for j, key in enumerate(['B1', 'E4', 'G', 'F']):
            v = contrasts[ds][key]
            mid, lo, hi = np.array([v['delta'], *v['ci95']]) * 100
            ax.errorbar(
                mid,
                3 - j + 0.21 * (1 - i),
                xerr=[[mid - lo], [hi - mid]],
                color=color,
                fmt='os^'[i],
                ms=4,
                capsize=2,
                lw=1.05,
                label=label if j == 0 else None,
            )
    ax.set_yticks(
        [3, 2, 1, 0],
        [
            'B1 · Bỏ whitening',
            'E4 · Chỉ tác vụ mới nhất',
            'G · Hiệp phương sai\nđặc trưng',
            'F · Toàn bộ ngân sách\ncho mẫu',
        ],
    )
    ax.set_xlim(-2, 10)
    ax.set_ylim(-0.52, 3.52)
    ax.set_xlabel('Pixel AP của E trừ đối chứng (điểm %)')
    ax.legend(loc='lower center', bbox_to_anchor=(0.46, 1), ncol=3, frameon=False, fontsize=7.5)
    save(fig, 'F09b_doi_chung', contrasts)


def long_data():
    SOURCES.clear()
    spec = Path('exps/khang/rigel_rep01/SPEC.md')
    SOURCES[str(spec)] = sha256(spec.read_bytes()).hexdigest()
    rows = {}
    for k in 'abc':
        state = read(LONG / f'LONG_long27_{k}2711.json')
        met = read(LONG / f'LONG_METRICS_long27_{k}2711.json')
        assert state['spec_sha256'] == met['spec_sha256'] == SOURCES[str(spec)]
        order = state['order']
        assert len(set(order)) == len(order) == 27 and state['seed'] == 2711
        counts = state['n_keys']['Q4T']
        tags = state['keys_per_task']['Q4T']
        assert list(map(sum, tags)) == counts and max(counts) == 18672
        assert all(max(v) <= 8388608 for v in state['bytes_per_stage'].values())
        removed = []
        for i in range(1, 27):
            assert len(tags[i]) == i + 1 and all(x <= y for x, y in zip(tags[i], tags[i - 1]))
            removed.append(100 * (counts[i - 1] - sum(tags[i][:-1])) / counts[i - 1])
        drift = state['drift_step']['Q4T']
        assert len(drift) == 26 and min(drift) >= 0
        stats = {}
        for arm in ('V1', 'F4', 'Q4TI', 'Q4T'):
            series = [sequence(met['cells'][t], arm, i, 27) for i, t in enumerate(order)]
            stats[arm] = summary(series)
            for key in ('pixel_ap', 'forgetting_ap', 'acquisition_ap'):
                assert abs(stats[arm][key] - met['summary'][arm][key]) < 1e-9
        rows[k] = dict(
            order=order,
            arms=stats,
            removed_pct=removed,
            drift_pct=[100 * d for d in drift],
            saturation=counts.index(18672) + 1,
        )
    a = rows['a']['order']
    assert rows['b']['order'] == a[::-1]
    assert rows['c']['order'] == [v for pair in zip(a[:12], a[15:]) for v in pair] + a[12:15]
    return rows


def stream(rows):
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.22))
    fig.subplots_adjust(left=0.162, right=0.99, bottom=0.19, top=0.825, wspace=0.11)
    for ax, key, title, end in zip(
        axes, ['pixel_ap', 'forgetting_ap'], ['Pixel AP cuối chuỗi (%) ↑', 'Pixel FM (điểm %) ↓'], [58, 6.6]
    ):
        ax.set_title(title, pad=11)
        ax.grid(axis='x')
        for i, (arm, label, col) in enumerate(
            [('Q4T', 'Q4T', TEAL), ('Q4TI', 'Q4T-I', BLUE), ('F4', 'F4', ORANGE), ('V1', 'FP16', GRAY)]
        ):
            for j, k in enumerate('abc'):
                v = rows[k]['arms'][arm][key] * 100
                y = 2 - j + (0.30 - 0.20 * i)
                ax.plot(v, y, marker='os^D'[i], ms=4, c=col, label=label if j == 0 else None)
                ax.annotate(
                    num(v),
                    (v, y),
                    xytext=(5, 0),
                    textcoords='offset points',
                    va='center',
                    fontsize=7,
                    color=col,
                    fontweight='bold' if i == 0 else 'normal',
                )
        for y in [0.5, 1.5]:
            ax.axhline(y, color='#cfdbe5', lw=0.6)
        ax.set_yticks([2, 1, 0], ['L-a\nTheo khối', 'L-b\nĐảo ngược', 'L-c\nXen kẽ'] if ax == axes[0] else [])
        ax.set_ylim(-0.47, 2.47)
        ax.set_xlim(49 if ax == axes[0] else 0, end)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        ncol=4,
        loc='lower center',
        frameon=False,
        handletextpad=0.3,
        borderaxespad=0.1,
    )
    save(fig, 'F17_chuoi_27', {k: v['arms'] for k, v in rows.items()})


def dynamics(rows):
    fig, axes = plt.subplots(2, 1, figsize=(WIDTH, 4.0), sharex=True)
    fig.subplots_adjust(left=0.105, right=0.97, top=0.80, bottom=0.14, hspace=0.55)
    for ax, key, title in zip(
        axes, ['removed_pct', 'drift_pct'], ['(a) Tỷ lệ mẫu cũ bị loại (%)', '(b) Mức thay đổi tương đối của W (%)']
    ):
        for k, clr, marker in zip('abc', [TEAL, BLUE, ORANGE], 'os^'):
            ax.plot(range(2, 28), rows[k][key], marker=marker, color=clr, ms=3, lw=1.15, label='L-' + k)
        ax.set_title(title, loc='left', pad=6)
        ax.grid(axis='y')
        ax.set_ylim(-0.6, 29 if ax == axes[0] else 25)
        ax.set_xlim(1.6, 27.4)
        ax.set_xticks([2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 27])
    axes[1].set_xlabel('Chặng học')
    fig.legend(*axes[0].get_legend_handles_labels(), loc='upper center', ncol=3, frameon=False)
    save(
        fig,
        'F18_hai_bo_nho',
        {k: {s: v[s] for s in ('order', 'saturation', 'removed_pct', 'drift_pct')} for k, v in rows.items()},
    )


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True, parents=True)
    data, contrasts = short_data()
    stability(data)
    matrix(data)
    forest(contrasts)
    rows = long_data()
    stream(rows)
    dynamics(rows)
