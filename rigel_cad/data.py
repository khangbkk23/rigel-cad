# rigel_cad/data.py
"""Dataset file lists for MVTec AD, VisA, MPDD and MVTec AD 2 (paths, labels, masks; no pixels are read)."""

from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass
from pathlib import Path

MVTEC_CATEGORIES = (
    'bottle',
    'cable',
    'capsule',
    'carpet',
    'grid',
    'hazelnut',
    'leather',
    'metal_nut',
    'pill',
    'screw',
    'tile',
    'toothbrush',
    'transistor',
    'wood',
    'zipper',
)
VISA_CATEGORIES = (
    'candle',
    'capsules',
    'cashew',
    'chewinggum',
    'fryum',
    'macaroni1',
    'macaroni2',
    'pcb1',
    'pcb2',
    'pcb3',
    'pcb4',
    'pipe_fryum',
)
MPDD_CATEGORIES = ('bracket_black', 'bracket_brown', 'bracket_white', 'connector', 'metal_plate', 'tubes')
CATEGORIES = {'mvtec': MVTEC_CATEGORIES, 'visa': VISA_CATEGORIES, 'mpdd': MPDD_CATEGORIES}
AD2_SPLITS = ('train', 'validation', 'test_public', 'test_private', 'test_private_mixed')
AD2_EXT = ('.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp')
ORDER_SALT = 'NANM-EVAL-01/order-c/v1'


@dataclass(frozen=True)
class Sample:
    relative_path: str
    label: int = 0  # 1 = anomalous (test only)
    mask_path: str | None = None  # relative to the dataset root


def stream_orders(dataset: str) -> dict[str, tuple[str, ...]]:
    """Registered task orders: a = alphabetical (canonical), b = reversed, c = salted-SHA256 permutation."""
    base = CATEGORIES[dataset]
    key = lambda t: hashlib.sha256(f'{ORDER_SALT}|{t}'.encode()).hexdigest()
    return {'a': tuple(base), 'b': tuple(reversed(base)), 'c': tuple(sorted(base, key=key))}


def _mvtec_style(root: Path, cat: str):
    train = [Sample(p.relative_to(root).as_posix()) for p in sorted((root / cat / 'train' / 'good').glob('*.png'))]
    test = []
    for d in sorted(p for p in (root / cat / 'test').iterdir() if p.is_dir()):
        for p in sorted(d.glob('*.png')):
            lab = int(d.name != 'good')
            mask = f'{cat}/ground_truth/{d.name}/{p.stem}_mask.png' if lab else None
            test.append(Sample(p.relative_to(root).as_posix(), lab, mask))
    return train, test


_VISA_ROWS: dict[str, list] = {}


def _visa(root: Path, cat: str):
    key = str(root)
    if key not in _VISA_ROWS:
        with open(root / 'split_csv' / '1cls.csv') as f:
            _VISA_ROWS[key] = list(csv.DictReader(f))
    mine = sorted((r for r in _VISA_ROWS[key] if r['object'] == cat), key=lambda r: r['image'])
    train = [Sample(r['image']) for r in mine if r['split'] == 'train']
    if not all(r['label'] == 'normal' for r in mine if r['split'] == 'train'):
        raise ValueError('VisA train split must be normal-only')
    test = [Sample(r['image'], int(r['label'] == 'anomaly'), r['mask'] or None) for r in mine if r['split'] == 'test']
    return train, test


def category_split(dataset: str, root, cat: str) -> tuple[list[Sample], list[Sample]]:
    """(train samples sorted by path, test samples in canonical order) of one category."""
    root = Path(root)
    train, test = _visa(root, cat) if dataset == 'visa' else _mvtec_style(root, cat)
    train = sorted(train, key=lambda s: s.relative_path)
    if not train or not test:
        raise ValueError(f'empty split for {dataset}/{cat} under {root}')
    if {s.relative_path for s in train} & {s.relative_path for s in test}:
        raise ValueError(f'train/test overlap in {dataset}/{cat}')
    return train, test


# ---------------------------------------------------------------------- MVTec AD 2
def ad2_scenarios(root) -> tuple[str, ...]:
    root = Path(root)
    return tuple(sorted(p.name for p in root.iterdir() if p.is_dir() and (p / 'train').is_dir()))


def ad2_files(root, scenario: str, split: str) -> list[str]:
    """Image files of one scenario/split (ground truth excluded), sorted, relative to root."""
    root = Path(root)
    base = root / scenario / split
    fs = sorted(
        p
        for p in base.rglob('*')
        if p.is_file() and p.suffix.lower() in AD2_EXT and 'ground_truth' not in p.relative_to(base).parts
    )
    return [str(p.relative_to(root)) for p in fs]


def ad2_mask_of(root, rel: str) -> Path | None:
    """Ground-truth mask of one test_public image: <scenario>/test_public/ground_truth/bad/<stem>_mask.png for an image
    under test_public/bad/, None for an image under test_public/good/ (all-normal).

    The label comes from the image's directory, never from its file name: in MVTec AD 2 every good test_public image
    shares its file name with a bad one (good/000_regular.png and bad/000_regular.png), so a stem-only lookup gives
    good images a defect mask. Releases up to 2026-11-26 had that defect (local AU-PRO / SegF1 only; see
    rigel_cad/README.md). A bad image without its mask is an error, not a silent all-normal mask."""
    root, parts = Path(root), Path(rel).parts
    if len(parts) != 4 or parts[1] != 'test_public' or parts[2] not in ('good', 'bad'):
        raise ValueError(f'not a test_public/{{good,bad}}/<file> image: {rel}')
    if parts[2] == 'good':
        return None
    m = root / parts[0] / 'test_public' / 'ground_truth' / 'bad' / f'{Path(rel).stem}_mask.png'
    if not m.is_file():
        raise FileNotFoundError(f'missing ground-truth mask for {rel}: {m}')
    return m
