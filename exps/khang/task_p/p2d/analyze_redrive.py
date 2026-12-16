# exps/khang/task_p/p2d/analyze_redrive.py
"""Unpinned re-drive of the pinned P2d analysis after a mechanical metadata defect."""

from __future__ import annotations

from exps.khang.task_p.p2d import analyze as analyze_module
from exps.khang.task_p.p2d.data import ORDERS
from exps.khang.task_p.p2d.experiment import load_protocol as locked_protocol


def patched_protocol():
    protocol = locked_protocol()
    protocol["orders"] = {order: list(ORDERS[order]) for order in ORDERS}
    return protocol


analyze_module.load_protocol = patched_protocol

if __name__ == "__main__":
    analyze_module.analyze()
