# models/hope_cad/__init__.py
"""Standalone HOPE representation-core namespace."""

from .continuum_memory import CMSCommitResult, CMSInspection, ContinuumMemorySystem
from .hope_block import HopeBlock, HOPECommitResult
from .self_modifying_titans import SelfModifyingTitans, SMTProjectionResult

__all__ = [
    "CMSCommitResult",
    "CMSInspection",
    "ContinuumMemorySystem",
    "HOPECommitResult",
    "HopeBlock",
    "SMTProjectionResult",
    "SelfModifyingTitans",
]
