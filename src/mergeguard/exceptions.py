"""Exceptions and warnings raised by mergeguard."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ._report import Issue, MergeReport


class MergeAuditError(ValueError):
    """Raised by :func:`mergeguard.safe_merge` when a merge fails its audit.

    The full :class:`~mergeguard.MergeReport` is available as ``.report`` and
    the issues that caused the failure as ``.issues``.
    """

    def __init__(self, report: MergeReport, issues: list[Issue]):
        self.report = report
        self.issues = issues
        lines = [f"Merge failed audit with {len(issues)} issue(s):"]
        lines += [f"  {i}" for i in issues]
        lines += ["", "Full report:", report.summary()]
        super().__init__("\n".join(lines))


class MergeAuditWarning(UserWarning):
    """Emitted by :func:`mergeguard.safe_merge` for warning-level issues."""
