# scripts/summarize_results.py
"""Index and summarise the curated results: results/INDEX.jsonl (one line per file) and results/SUMMARY.md.

python scripts/summarize_results.py index     # (re)build INDEX.jsonl; hand-written descriptions are kept
python scripts/summarize_results.py           # verify INDEX.jsonl against the files, write SUMMARY.md
python scripts/summarize_results.py --check   # verify only; exit 1 on any mismatch
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results'
INDEX = RESULTS / 'INDEX.jsonl'
SUMMARY = RESULTS / 'SUMMARY.md'
SUFFIXES = {'.json', '.jsonl', '.csv', '.md'}
SKIP = {INDEX.name, SUMMARY.name, 'README.md'}

# results/rigel_cad/<folder> -> code that produced it
RIGEL_CODE = {
    '': ('rigel_cad/pipeline.py', 'RIGEL-CAD continual stream (`rigel-cad stream`)'),
    'ad2': ('rigel_cad/ad2.py', 'RIGEL-CAD on MVTec AD 2 (`rigel-cad ad2`)'),
    'ad2_q4t': ('exps/khang/rigel_ad2_q4t/', 'MVTec AD 2 with int4_triangular storage'),
    'bench': ('rigel_cad/bench.py', 'speed and memory benchmark (`rigel-cad bench`)'),
    'bench_v111': ('rigel_cad/bench.py', 'speed and memory benchmark of release 1.1.1'),
    'budget_sweep': ('exps/khang/rigel_budget_00/', 'budget curve 2-24 MiB, both storage formats'),
    'eng_01': ('exps/khang/rigel_eng_01/', 'release 1.1.1 engineering check (bitwise-identical results)'),
    'headroom': ('exps/khang/rigel_headroom_00/', 'headroom review of the memory family'),
    'nl01': ('exps/khang/rigel_nl01/', 'RIGEL-NL-01 slow-geometry study'),
    'paper': ('rigel_cad/paper_tables.py', 'paper tables (copied from the locked research results)'),
    'paper_v111': ('rigel_cad/paper_tables.py', 'paper tables of release 1.1.1'),
    'q4t_integration': ('exps/khang/rigel_q4t_int/', 'int4_triangular storage integration and verification'),
    'rep01': ('exps/khang/rigel_rep01/', 'RIGEL-REP-01 representation study'),
}
KINDS = [
    (r'^RESULTS?[_.]', 'results'),
    (r'^METRICS', 'metrics'),
    (r'SUMMARY', 'summary'),
    (r'TABLES?|\.csv$', 'table'),
    (r'LEDGER|\.jsonl$', 'ledger'),
    (r'PREREG|LOCK|PROTOCOL|SPEC|PLAN|REGISTRATION|CONTRACT', 'protocol'),
    (r'AUDIT|VERIFY|CHECK|COMPARE|PARITY|VERDICT|DECISION', 'verification'),
    (r'\.md$', 'notes'),
]
KIND_TEXT = {
    'results': 'Results',
    'metrics': 'Metrics',
    'summary': 'Summary',
    'table': 'Table',
    'ledger': 'Run ledger',
    'protocol': 'Pre-registered protocol / lock',
    'verification': 'Verification record',
    'notes': 'Notes',
    'data': 'Measurements',
}
DATASETS = {'mvtec': 'MVTec AD', 'visa': 'VisA', 'mpdd': 'MPDD', 'ad2': 'MVTec AD 2'}
HEADLINE = re.compile(r'(pixel_ap|image_auroc|i_auroc|p_aupr|au_pro|aupro|forgetting)', re.I)
VERDICT_KEYS = ('verdict', 'outcome', 'decision', 'status', 'pass')


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def experiment_of(rel: Path) -> tuple[str, str]:
    """(group, experiment) of a results file, e.g. ('hope_cad', 'g3e_paper_01')."""
    parts = rel.parts[1:]
    group = parts[0]
    exp = parts[1] if len(parts) > 2 else ''
    return group, exp


def code_and_purpose(group: str, exp: str) -> tuple[str | None, str]:
    if group == 'rigel_cad':
        return RIGEL_CODE.get(exp, (None, f'RIGEL-CAD {exp}'))
    d = ROOT / 'exps' / 'khang' / exp
    if not d.is_dir():
        return None, exp
    pys = [p for p in sorted(d.rglob('*.py')) if not p.name.startswith(('test_', '__init__'))]
    main = next((p for p in pys if p.name == 'run.py'), None) or (pys[0] if pys else None)
    doc = ast.get_docstring(ast.parse(main.read_text(encoding='utf-8'))) if main else None
    return f'exps/khang/{exp}/', (doc.strip().split('\n')[0] if doc else exp)


def kind_of(name: str) -> str:
    return next((k for pat, k in KINDS if re.search(pat, name, re.I)), 'data')


def describe(rel: Path, purpose: str) -> str:
    kind = kind_of(rel.name)
    m = re.search(r'(mvtec|visa|mpdd|ad2)(?:_([abc])(\d{4}))?', rel.stem, re.I)
    cell = ''
    if m:
        cell = DATASETS[m.group(1).lower()]
        if m.group(2):
            cell += f', order {m.group(2)}, seed {m.group(3)}'
        cell = f' ({cell})'
    if 'int4tri' in rel.stem:
        cell += ' [int4_triangular]'
    return f'{KIND_TEXT[kind]}{cell}: {purpose}'


def build_index() -> list[dict]:
    old = {e['path']: e for e in read_index()} if INDEX.exists() else {}
    rows = []
    for p in sorted(RESULTS.rglob('*')):
        if not p.is_file() or p.suffix not in SUFFIXES or p.name in SKIP:
            continue
        rel = p.relative_to(ROOT)
        group, exp = experiment_of(rel)
        code, purpose = code_and_purpose(group, exp)
        prev = old.get(rel.as_posix(), {})
        rows.append(
            {
                'path': rel.as_posix(),
                'group': group,
                'experiment': exp or group,
                'kind': kind_of(p.name),
                'description': prev.get('description') or describe(rel, purpose),
                'code': code,
                'bytes': p.stat().st_size,
                'sha256': sha256(p),
            }
        )
    INDEX.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf-8')
    return rows


def read_index() -> list[dict]:
    return [json.loads(l) for l in INDEX.read_text(encoding='utf-8').splitlines() if l.strip()]


def verify(rows: list[dict]) -> list[str]:
    problems = []
    listed = set()
    for r in rows:
        p = ROOT / r['path']
        listed.add(r['path'])
        if not p.is_file():
            problems.append(f'missing: {r["path"]}')
        elif sha256(p) != r['sha256']:
            problems.append(f'changed: {r["path"]}')
    for p in RESULTS.rglob('*'):
        if p.is_file() and p.suffix in SUFFIXES and p.name not in SKIP and p.relative_to(ROOT).as_posix() not in listed:
            problems.append(f'not indexed: {p.relative_to(ROOT).as_posix()}')
    return problems


def headline(obj, prefix='', depth=0, out=None):
    """Collect top-level verdict fields and headline metrics (scalars only, two levels deep)."""
    out = {} if out is None else out
    if not isinstance(obj, dict) or depth > 1:
        return out
    for k, v in obj.items():
        key = f'{prefix}{k}'
        if isinstance(v, (int, float, str, bool)) and (k.lower() in VERDICT_KEYS or HEADLINE.search(k)):
            if not isinstance(v, str) or len(v) <= 60:
                out[key] = round(v, 4) if isinstance(v, float) else v
        elif isinstance(v, dict):
            headline(v, f'{key}.', depth + 1, out)
        if len(out) >= 6:
            break
    return out


def write_summary(rows: list[dict]) -> None:
    by_exp: dict[tuple[str, str], list[dict]] = {}
    for r in rows:
        by_exp.setdefault((r['group'], r['experiment']), []).append(r)
    lines = [
        '# Results summary',
        '',
        'Generated by `python scripts/summarize_results.py` from `results/INDEX.jsonl`.',
        '',
    ]
    for group in ('rigel_cad', 'hope_cad'):
        exps = sorted(k for k in by_exp if k[0] == group)
        if not exps:
            continue
        title = 'RIGEL-CAD (final method)' if group == 'rigel_cad' else 'Research experiments (exps/khang/)'
        lines += [
            f'## {title}',
            '',
            '| Experiment | Code | Files | Headline (from results / metrics / summary files) |',
            '|---|---|---|---|',
        ]
        for key in exps:
            items = by_exp[key]
            heads = {}
            for r in items:
                if r['kind'] in ('results', 'metrics', 'summary', 'verification') and r['path'].endswith('.json'):
                    try:
                        h = headline(json.loads((ROOT / r['path']).read_text(encoding='utf-8')))
                    except (json.JSONDecodeError, UnicodeDecodeError):
                        continue
                    for k, v in h.items():
                        heads.setdefault(k, v)
                if len(heads) >= 4:
                    break
            head = '; '.join(f'`{k}`={v}' for k, v in list(heads.items())[:4]) or '-'
            code = f'`{items[0]["code"]}`' if items[0]['code'] else '-'
            lines.append(f'| `{key[1]}` | {code} | {len(items)} | {head} |')
        lines.append('')
    SUMMARY.write_text('\n'.join(lines), encoding='utf-8')


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('cmd', nargs='?', choices=('summary', 'index'), default='summary')
    ap.add_argument('--check', action='store_true', help='verify only; exit 1 on mismatch')
    a = ap.parse_args(argv)
    if a.cmd == 'index':
        rows = build_index()
        print(f'{INDEX.relative_to(ROOT)}: {len(rows)} files')
        return 0
    rows = read_index()
    problems = verify(rows)
    for p in problems:
        print(p)
    if a.check:
        return 1 if problems else 0
    write_summary(rows)
    print(f'{SUMMARY.relative_to(ROOT)}: {len(rows)} files, {len(problems)} problems')
    return 1 if problems else 0


if __name__ == '__main__':
    sys.exit(main())
