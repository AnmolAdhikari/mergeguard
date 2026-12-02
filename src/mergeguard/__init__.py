"""mergeguard - catch bad pandas merges before they silently corrupt your data."""

from __future__ import annotations

from . import _accessor  # noqa: F401  (registers DataFrame.guard)
from ._audit import audit_merge, safe_merge
from ._report import Issue, MergeReport, NearMiss, SideStats
from .exceptions import MergeAuditError, MergeAuditWarning

__all__ = [
    "Issue",
    "MergeAuditError",
    "MergeAuditWarning",
    "MergeReport",
    "NearMiss",
    "SideStats",
    "audit_merge",
    "safe_merge",
]

__version__ = "0.1.0"
