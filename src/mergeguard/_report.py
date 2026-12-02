"""Report objects returned by :func:`mergeguard.audit_merge`."""

from __future__ import annotations

import html
from dataclasses import dataclass, field
from typing import Any, Literal

import pandas as pd

Severity = Literal["error", "warning", "info"]

_SEVERITY_ORDER = {"error": 0, "warning": 1, "info": 2}
_SEVERITY_LABEL = {"error": "[ERROR]", "warning": "[WARN ]", "info": "[INFO ]"}


@dataclass(frozen=True)
class Issue:
    """A single finding about a merge.

    Attributes
    ----------
    severity:
        ``"error"`` (the merge will fail or an expectation was violated),
        ``"warning"`` (the merge will run but the result is probably wrong),
        or ``"info"`` (worth knowing, often expected).
    code:
        Stable machine-readable identifier, e.g. ``"many_to_many"``.
    message:
        Human-readable explanation.
    """

    severity: Severity
    code: str
    message: str

    def __str__(self) -> str:
        return f"{_SEVERITY_LABEL[self.severity]} {self.code}: {self.message}"


@dataclass(frozen=True)
class SideStats:
    """Key statistics for one side (left or right) of a merge."""

    rows: int
    distinct_keys: int
    duplicate_keys: int
    rows_in_duplicate_keys: int
    null_key_rows: int
    matched_rows: int | None
    unmatched_rows: int | None
    unmatched_keys: int | None
    unmatched_sample: pd.DataFrame = field(repr=False)
    duplicate_sample: pd.DataFrame = field(repr=False)

    @property
    def is_unique(self) -> bool:
        """True if every key value appears at most once on this side."""
        return self.duplicate_keys == 0

    @property
    def match_rate(self) -> float | None:
        """Fraction of rows on this side that find a partner on the other side."""
        if self.matched_rows is None:
            return None
        return 1.0 if self.rows == 0 else self.matched_rows / self.rows


@dataclass(frozen=True)
class NearMiss:
    """Unmatched keys that *would* match after normalisation.

    Normalisation strips whitespace, ignores case and treats numbers and
    numeric strings alike (``"42"``, ``" 42 "``, ``42`` and ``42.0`` are
    all the same key).
    """

    left_keys: int
    left_rows: int
    right_keys: int
    right_rows: int
    examples: list[tuple[Any, Any]]


@dataclass(frozen=True)
class MergeReport:
    """Everything mergeguard found out about a prospective merge.

    The report is computed from key counts only; the merge itself is not
    performed, so auditing is cheap even when the merge would explode.
    """

    how: str
    left_on: list[Any]
    right_on: list[Any]
    left: SideStats
    right: SideStats
    expected_rows: int | None
    relationship: str
    many_to_many_keys: int
    null_key_match_rows: int
    near_miss: NearMiss | None
    column_collisions: list[Any]
    key_dtypes: list[tuple[str, str]]
    issues: list[Issue]

    # ------------------------------------------------------------------ props
    @property
    def ok(self) -> bool:
        """True when there are no error-level issues."""
        return not self.errors

    @property
    def errors(self) -> list[Issue]:
        return [i for i in self.issues if i.severity == "error"]

    @property
    def warnings(self) -> list[Issue]:
        return [i for i in self.issues if i.severity == "warning"]

    @property
    def row_growth(self) -> float | None:
        """``expected_rows / left rows`` (``None`` if unknown or left is empty)."""
        if self.expected_rows is None or self.left.rows == 0:
            return None
        return self.expected_rows / self.left.rows

    def has_issue(self, code: str) -> bool:
        """True if an issue with the given ``code`` was reported."""
        return any(i.code == code for i in self.issues)

    # ---------------------------------------------------------------- actions
    def raise_for_issues(self, strict: bool = False) -> MergeReport:
        """Raise :class:`MergeAuditError` on errors (and warnings if ``strict``).

        Returns ``self`` so it can be chained.
        """
        from .exceptions import MergeAuditError

        failing = self.errors + (self.warnings if strict else [])
        if failing:
            raise MergeAuditError(self, failing)
        return self

    # ------------------------------------------------------------ rendering
    def _table_rows(self) -> list[tuple[str, str, str]]:
        def n(v: int | None) -> str:
            return "?" if v is None else f"{v:,}"

        def pct(side: SideStats) -> str:
            if side.unmatched_rows is None:
                return "?"
            share = 0.0 if side.rows == 0 else side.unmatched_rows / side.rows
            return f"{side.unmatched_rows:,} ({share:.1%})"

        L, R = self.left, self.right
        return [
            ("rows", n(L.rows), n(R.rows)),
            ("distinct keys", n(L.distinct_keys), n(R.distinct_keys)),
            ("duplicated keys", n(L.duplicate_keys), n(R.duplicate_keys)),
            ("null-key rows", n(L.null_key_rows), n(R.null_key_rows)),
            ("matched rows", n(L.matched_rows), n(R.matched_rows)),
            ("unmatched rows", pct(L), pct(R)),
        ]

    def _expected_line(self) -> str:
        if self.expected_rows is None:
            return "unknown (merge would fail)"
        growth = self.row_growth
        tail = f"  ({growth:.2f}x left rows)" if growth is not None else ""
        return f"{self.expected_rows:,}{tail}"

    def summary(self) -> str:
        """Plain-text summary, also used by ``print(report)``."""
        keys = (
            repr(self.left_on)
            if self.left_on == self.right_on
            else f"{self.left_on!r} -> {self.right_on!r}"
        )
        lines = [f"MergeReport  how={self.how!r}  on={keys}", "-" * 60]
        rows = self._table_rows()
        w0 = max(len(r[0]) for r in rows)
        w1 = max(max(len(r[1]) for r in rows), 4)
        lines.append(f"{'':<{w0}}  {'left':>{w1}}   right")
        for label, lv, rv in rows:
            lines.append(f"{label:<{w0}}  {lv:>{w1}}   {rv}")
        lines.append("")
        rel = self.relationship
        if self.many_to_many_keys:
            rel += f"  ({self.many_to_many_keys:,} key(s) match many-to-many)"
        lines.append(f"relationship   {rel}")
        lines.append(f"output rows    {self._expected_line()}")
        lines.append("")
        if self.issues:
            lines.append("Issues")
            for issue in sorted(self.issues, key=lambda i: _SEVERITY_ORDER[i.severity]):
                lines.append(f"  {issue}")
        else:
            lines.append("No issues found.")
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.summary()

    def __repr__(self) -> str:
        return self.summary()

    def _repr_html_(self) -> str:
        esc = html.escape
        colors = {"error": "#c0392b", "warning": "#b9770e", "info": "#5d6d7e"}
        rows = "".join(
            f"<tr><th style='text-align:left'>{esc(a)}</th>"
            f"<td style='text-align:right'>{esc(b)}</td>"
            f"<td style='text-align:right'>{esc(c)}</td></tr>"
            for a, b, c in self._table_rows()
        )
        issues = "".join(
            f"<li><b style='color:{colors[i.severity]}'>{i.severity.upper()}</b> "
            f"<code>{esc(i.code)}</code> {esc(i.message)}</li>"
            for i in sorted(self.issues, key=lambda i: _SEVERITY_ORDER[i.severity])
        ) or "<li>No issues found.</li>"
        keys = esc(repr(self.left_on) if self.left_on == self.right_on
                   else f"{self.left_on!r} -> {self.right_on!r}")
        return (
            "<div class='mergeguard-report'>"
            f"<p><b>MergeReport</b> how=<code>{esc(self.how)}</code> on=<code>{keys}</code></p>"
            "<table><thead><tr><th></th><th>left</th><th>right</th></tr></thead>"
            f"<tbody>{rows}</tbody></table>"
            f"<p>relationship <b>{esc(self.relationship)}</b> &middot; "
            f"output rows <b>{esc(self._expected_line())}</b></p>"
            f"<ul>{issues}</ul></div>"
        )

    def to_dict(self) -> dict[str, Any]:
        """JSON-serialisable representation (handy for logging pipelines)."""

        def side(s: SideStats) -> dict[str, Any]:
            return {
                "rows": s.rows,
                "distinct_keys": s.distinct_keys,
                "duplicate_keys": s.duplicate_keys,
                "rows_in_duplicate_keys": s.rows_in_duplicate_keys,
                "null_key_rows": s.null_key_rows,
                "matched_rows": s.matched_rows,
                "unmatched_rows": s.unmatched_rows,
                "unmatched_keys": s.unmatched_keys,
                "match_rate": s.match_rate,
                "unmatched_sample": _records(s.unmatched_sample),
                "duplicate_sample": _records(s.duplicate_sample),
            }

        nm = self.near_miss
        return {
            "how": self.how,
            "left_on": [_jsonable(k) for k in self.left_on],
            "right_on": [_jsonable(k) for k in self.right_on],
            "left": side(self.left),
            "right": side(self.right),
            "expected_rows": self.expected_rows,
            "row_growth": self.row_growth,
            "relationship": self.relationship,
            "many_to_many_keys": self.many_to_many_keys,
            "null_key_match_rows": self.null_key_match_rows,
            "near_miss": None if nm is None else {
                "left_keys": nm.left_keys,
                "left_rows": nm.left_rows,
                "right_keys": nm.right_keys,
                "right_rows": nm.right_rows,
                "examples": [[_jsonable(a), _jsonable(b)] for a, b in nm.examples],
            },
            "column_collisions": [_jsonable(c) for c in self.column_collisions],
            "key_dtypes": [list(p) for p in self.key_dtypes],
            "issues": [
                {"severity": i.severity, "code": i.code, "message": i.message}
                for i in self.issues
            ],
            "ok": self.ok,
        }


def _jsonable(v: Any) -> Any:
    if isinstance(v, tuple):
        return [_jsonable(x) for x in v]
    if v is None or isinstance(v, (bool, int, float, str)):
        if isinstance(v, float) and v != v:  # NaN
            return None
        return v
    try:
        if pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass
    if hasattr(v, "item"):  # numpy scalar
        try:
            return _jsonable(v.item())
        except (TypeError, ValueError):
            pass
    return str(v)


def _records(df: pd.DataFrame) -> list[dict[str, Any]]:
    return [
        {str(k): _jsonable(v) for k, v in rec.items()}
        for rec in df.to_dict(orient="records")
    ]
