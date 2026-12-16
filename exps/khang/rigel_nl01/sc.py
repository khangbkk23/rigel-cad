# exps/khang/rigel_nl01/sc.py
"""RIGEL-NL-01 candidate: state-consistent residual geometry (SC)."""

from __future__ import annotations

import time
from typing import Optional

import torch

from rigel_cad import ops
from rigel_cad.config import TOKEN_DIM
from rigel_cad.model import INT4_TRI, RigelCAD, RigelState, TaskFit

CHUNK = 2048


@torch.no_grad()
def state_residual_moment(x16: torch.Tensor, keys: torch.Tensor, chunk: int = CHUNK):
    """Uncentred second moment of r = x - nearest stored key (Euclidean), over all task tokens.
    x16: [N, D] fp16 unit tokens (device); keys: [M, D] keys as scored (fp16 or fp32, same device).
    Returns (S [D, D] fp64 CPU, N). Same chunked fp32 arithmetic as ops.residual_moment."""
    K = keys.float()
    S = torch.zeros(TOKEN_DIM, TOKEN_DIM, dtype=torch.float64, device=x16.device)
    for i in range(0, len(x16), chunk):
        x = x16[i : i + chunk].float()
        j = ops.sqdist(x, K).argmin(1)
        r = x - K[j]
        S += (r.T @ r).double()
    return S.cpu(), len(x16)


class SCRigelCAD(RigelCAD):
    """RIGEL-CAD with the state-consistent slow write. Persistent state, file format and scoring are the package's."""

    @torch.no_grad()
    def write_task_sc(self, fit: TaskFit, x16: torch.Tensor, name: str | None = None) -> RigelState:
        """fit: the shipped per-task fit (its keys16 are written; its S / n are NOT used); x16: the task's training
        tokens [N, 768] fp16 (the same tokens the fit was computed from)."""
        if len(x16) != fit.n_tokens:
            raise ValueError('tokens do not match the fit')
        t0 = time.time()
        dev = self.config.device
        self.fast.write(fit.keys16.to(dev))
        S_t, n_t = state_residual_moment(x16.to(dev), self.fast.keys)
        self.slow.write(S_t, n_t)
        self.update_seconds += time.time() - t0
        self.n_tasks += 1
        self.task_names.append(name or f'task{self.n_tasks - 1}')
        self._prep = None
        st = self.state()
        if self.keep_history:
            if st.storage == INT4_TRI:
                self.history.append(RigelState(None, st.W, st.n_tasks, st.bytes, INT4_TRI, st.q4, st.scale))
            else:
                self.history.append(st)
        return st
