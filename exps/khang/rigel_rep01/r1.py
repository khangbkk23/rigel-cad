# exps/khang/rigel_rep01/r1.py
"""RIGEL-REP-01 representation R1 (SPEC.md §2): one frozen DINOv2-reg ViT-B/14 pass, two block groups."""

from __future__ import annotations

import json
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from rigel_cad import ops
from rigel_cad.config import TOKEN_DIM, TOKENS_PER_IMAGE
from rigel_cad.encoders import DECODE_AHEAD, DECODE_WORKERS, RigelDinoEncoder, _DinoV2Reg, file_sha256

EARLY = (2, 3, 4, 5)
CURRENT = (6, 7, 8, 9)
W_FUSE = 0.5
PREFIX = _DinoV2Reg.num_prefix  # 5 = CLS + 4 registers
N_TOK = 1 + 4 + TOKENS_PER_IMAGE  # 789


def fuse(g_current: torch.Tensor, g_early: torch.Tensor) -> torch.Tensor:
    """[..., 768] raw group means (prefix already removed) -> fp32 unit R1 tokens."""
    uc = ops.unit(g_current.reshape(-1, TOKEN_DIM))
    ue = ops.unit(g_early.reshape(-1, TOKEN_DIM))
    return ops.unit(W_FUSE * uc + W_FUSE * ue)


class R1Encoder(RigelDinoEncoder):
    representation = 'r1'  # checkpoint lookup uses the inherited name 'dinov2_vitb14_reg4'

    @torch.no_grad()
    def groups(self, x: torch.Tensor):
        """(g_current, g_early) [B, 784, 768] fp32, prefix removed; one pass through blocks 0..9."""
        m = self.model
        h, out = m.prepare_tokens(x), {}
        for i, blk in enumerate(m.blocks[: CURRENT[-1] + 1]):
            h = blk(h)
            out[i] = h
        gc = torch.stack([out[i] for i in CURRENT], dim=1).mean(dim=1)
        ge = torch.stack([out[i] for i in EARLY], dim=1).mean(dim=1)
        if tuple(gc.shape[1:]) != (N_TOK, TOKEN_DIM) or gc.shape != ge.shape:
            raise RuntimeError(f'DINOv2 token shape {tuple(gc.shape)}')
        return gc[:, PREFIX:, :].float().contiguous(), ge[:, PREFIX:, :].float().contiguous()

    @torch.no_grad()
    def both(self, x: torch.Tensor):
        """(canonical fp16 unit tokens, R1 fp16 unit tokens), each [B, 784, 768]."""
        gc, ge = self.groups(x)
        B = len(x)
        canon = ops.unit(gc.reshape(-1, TOKEN_DIM)).half().reshape(B, TOKENS_PER_IMAGE, TOKEN_DIM)
        r1 = fuse(gc, ge).half().reshape(B, TOKENS_PER_IMAGE, TOKEN_DIM)
        return canon, r1

    @torch.no_grad()
    def tokens(self, x: torch.Tensor) -> torch.Tensor:
        return self.both(x)[1]

    @torch.no_grad()
    def encode_both(self, paths, batch: int = 8, workers: int = None, want_canon: bool = False):
        """R1 (and optionally canonical) fp16 tokens of image files, decoded by threads exactly like
        RigelEncoder.encode_paths (same preprocess, same batches)."""
        paths = list(paths)
        workers = DECODE_WORKERS if workers is None else workers
        chunks = [paths[i : i + batch] for i in range(0, len(paths), batch)]
        r1s, cans = [], []
        with ThreadPoolExecutor(max(1, workers)) as ex:
            pending, nxt = deque(), 0
            for _ in range(len(chunks)):
                while nxt < len(chunks) and len(pending) < DECODE_AHEAD:
                    pending.append([ex.submit(self.preprocess, p) for p in chunks[nxt]])
                    nxt += 1
                x = torch.stack([f.result() for f in pending.popleft()]).to(self.device)
                c, r = self.both(x)
                r1s.append(r.cpu())
                if want_canon:
                    cans.append(c.cpu())
        r1 = torch.cat(r1s) if r1s else torch.empty(0, TOKENS_PER_IMAGE, TOKEN_DIM, dtype=torch.float16)
        return (r1, torch.cat(cans)) if want_canon else r1


def save_tokens(path: Path, rows, tok: torch.Tensor, seconds: float):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'rows': list(rows), 'tokens': tok}, path)
    path.with_suffix('.json').write_text(
        json.dumps(
            {
                'sha256': file_sha256(path),
                'n': len(rows),
                'representation': 'R1',
                'early': EARLY,
                'current': CURRENT,
                'w_fuse': W_FUSE,
                'seconds': seconds,
                'written': time.strftime('%Y-%m-%dT%H:%M:%S'),
            },
            indent=1,
        )
    )


def load_tokens(path: Path, rows=None, verify: bool = True) -> torch.Tensor:
    meta = json.loads(path.with_suffix('.json').read_text())
    if verify and file_sha256(path) != meta['sha256']:
        raise RuntimeError(f'R1 token cache changed: {path}')
    d = torch.load(path, weights_only=True)
    if rows is not None and d['rows'] != list(rows):
        raise RuntimeError(f'R1 token cache rows differ: {path}')
    return d['tokens']
