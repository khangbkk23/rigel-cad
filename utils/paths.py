# utils/paths.py
"""Machine-specific locations, read from environment variables (defaults are relative to the repository root)."""

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
CACHE_ROOT = Path(os.environ.get('RIGEL_CACHE', REPO_ROOT / 'cache'))
MVTEC_AD2_ROOT = Path(os.environ.get('MVTEC_AD2_ROOT', REPO_ROOT / 'data/mvtec_ad_2'))
MVTEC_EVAL_CODE = Path(os.environ.get('MVTEC_EVAL_CODE', REPO_ROOT / 'externals/mvtec_ad_evaluation'))
MVTEC_AD2_UTILS = Path(os.environ.get('MVTEC_AD2_UTILS', REPO_ROOT / 'externals/MVTecAD2_public_code_utils'))
