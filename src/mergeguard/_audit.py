"""Core audit logic."""

from __future__ import annotations

import math
import warnings
from collections.abc import Hashable, Sequence
from decimal import Decimal
from typing import Any, Literal

import numpy as np
import pandas as pd
from pandas.api import types as pdt

from ._report import Issue, MergeReport, NearMiss, SideStats
from .exceptions import MergeAuditError, MergeAuditWarning

How = Literal["inner", "left", "right", "outer"]
Keys = Hashable | Sequence[Hashable] | None

_VALIDATE_ALIASES = {
    "1:1": "1:1", "one_to_one": "1:1",
    "1:m": "1:m", "one_to_many": "1:m",
    "m:1": "m:1", "many_to_one": "m:1",
    "m:m": "m:m", "many_to_many": "m:m",
}
_HOWS = ("inner", "left", "right", "outer")
_NUMERIC = {"integer", "float"}


# --------------------------------------------------------------------- helpers
def _as_list(keys: Keys) -> list[Hashable]:
    if isinstance(keys, (list, tuple)):
        return list(keys)
    return [keys]


def _resolve_keys(
    left: pd.DataFrame, right: pd.DataFrame, on: Keys, left_on: Keys, right_on: Keys
) -> tuple[list[Hashable], list[Hashable]]:
    if on is not None:
        if left_on is not None or right_on is not None:
            raise TypeError("Pass either `on` or `left_on`/`right_on`, not both.")
        lk = rk = _as_list(on)
    elif left_on is not None and right_on is not None:
        lk, rk = _as_list(left_on), _as_list(right_on)
        if len(lk) != len(rk):
            raise ValueError(
                f"left_on has {len(lk)} key(s) but right_on has {len(rk)}."
            )
    elif left_on is None and right_on is None:
        lk = rk = [c for c in left.columns if c in set(right.columns)]
        if not lk:
            raise ValueError("No common columns to merge on; pass `on=`.")
    else:
        raise TypeError("Pass both `left_on` and `right_on`.")
    if not lk:
        raise ValueError("At least one key column is required.")
    for side, df, keys in (("left", left, lk), ("right", right, rk)):
        missing = [k for k in keys if k not in df.columns]
        if missing:
            raise KeyError(f"Key column(s) {missing!r} not found in {side} DataFrame.")
    return lk, rk


def _kind(s: pd.Series) -> str:
    """Coarse logical type of a key column."""
    dt = s.dtype
    if isinstance(dt, pd.CategoricalDtype):
        return _kind(pd.Series(dt.categories))
    if pdt.is_bool_dtype(dt):
        return "bool"
    if pdt.is_integer_dtype(dt):
        return "integer"
    if pdt.is_float_dtype(dt):
        return "float"
    if pdt.is_datetime64_any_dtype(dt):
        return "datetime"
    if pdt.is_timedelta64_dtype(dt):
        return "timedelta"
    inferred = pdt.infer_dtype(s, skipna=True)
    return {
        "string": "string",
        "empty": "empty",
        "integer": "integer",
        "floating": "float",
        "mixed-integer-float": "float",
        "decimal": "float",
        "boolean": "bool",
        "datetime": "datetime",
        "datetime64": "datetime",
        "date": "datetime",
        "timedelta": "timedelta",
        "timedelta64": "timedelta",
        "mixed": "mixed",
        "mixed-integer": "mixed",
    }.get(inferred, "other")


def _canon_value(v: Any) -> str | None:
    """Normalise a key value for near-miss detection."""
    if v is None or v is pd.NA or v is pd.NaT:
        return None
    if isinstance(v, (bool, np.bool_)):
        return "b:" + str(bool(v)).lower()
    if isinstance(v, (int, np.integer)):
        return "n:" + str(int(v))
    if isinstance(v, (float, np.floating, Decimal)):
        f = float(v)
        if math.isnan(f):
            return None
        return _canon_number(f)
    if isinstance(v, pd.Timestamp):
        if v.tz is None and v == v.normalize():
            return "s:" + v.strftime("%Y-%m-%d")
        return "s:" + v.isoformat()
    t = str(v).strip().casefold()
    try:
        f = float(t.replace(",", "")) if t else math.nan
    except ValueError:
        return "s:" + t
    if math.isfinite(f):
        return _canon_number(f)
    return "s:" + t


def _canon_number(f: float) -> str:
    if math.isfinite(f) and f.is_integer():
        return "n:" + str(int(f))
    return "n:" + repr(f)


def _canon_numeric(num: pd.Series) -> pd.Series:
    """Vectorised ``_canon_number`` for a float Series (NaN -> None)."""
    out = pd.Series([None] * len(num), index=num.index, dtype=object)
    finite = num.notna() & np.isfinite(num.to_numpy(dtype=float, na_value=np.nan))
    whole = finite & (num == np.floor(num)) & (num.abs() < 2**53)
    out[whole] = "n:" + num[whole].astype("int64").astype(str)
    rest = finite & ~whole
    if rest.any():
        out[rest] = num[rest].map(lambda f: "n:" + repr(float(f)))
    return out


def _canon(s: pd.Series) -> pd.Series:
    """Normalised keys for near-miss detection (vectorised where possible)."""
    kind = _kind(s)
    if kind in ("integer", "float"):
        return _canon_numeric(pd.to_numeric(s.astype(object), errors="coerce").astype(float))
    if kind == "string":
        t = s.astype("string").str.strip().str.casefold()
        num = pd.to_numeric(t.str.replace(",", "", regex=False), errors="coerce")
        num = num.astype(float)
        out = ("s:" + t).astype(object)
        out[t.isna()] = None
        canon_num = _canon_numeric(num)
        isnum = canon_num.notna()
        out[isnum] = canon_num[isnum]
        return out
    return s.astype(object).map(_canon_value)


def _key_counts(df: pd.DataFrame, keys: list[Hashable], names: list[str]) -> pd.DataFrame:
    sub = df.loc[:, keys]
    sub.columns = names
    if len(sub) == 0:
        out = sub.iloc[:0].copy()
        out["n"] = pd.Series(dtype="int64")
        return out
    return (
        sub.groupby(names, dropna=False, sort=False, observed=True)
        .size()
        .rename("n")
        .reset_index()
    )


def _rename_sample(frame: pd.DataFrame, names: list[str], keys: list[Hashable],
                   count_col: str, sample: int) -> pd.DataFrame:
    top = frame.sort_values(count_col, ascending=False, kind="stable").head(sample)
    out = top[names + [count_col]].copy()
    out.columns = list(keys) + ["rows"]
    return out.reset_index(drop=True)


def _key_repr(df: pd.DataFrame, n: int = 3) -> str:
    """Render the first ``n`` key tuples of a sample frame for messages."""
    keys = [c for c in df.columns if c != "rows"]
    vals = []
    for rec in df.head(n).itertuples(index=False):
        tup = tuple(rec[: len(keys)])
        vals.append(repr(tup[0]) if len(tup) == 1 else repr(tup))
    return ", ".join(vals)


def _pick(row: Any, names: list[str]) -> Any:
    vals = tuple(row[n] for n in names)
    return vals[0] if len(vals) == 1 else vals


def _near_miss(lu: pd.DataFrame, ru: pd.DataFrame, names: list[str],
               sample: int) -> NearMiss | None:
    """Unmatched left keys whose normalised form equals an unmatched right key."""
    if lu.empty or ru.empty:
        return None
    cnames = [f"__c{i}" for i in range(len(names))]
    l2 = lu[names + ["n_l"]].copy()
    r2 = ru[names + ["n_r"]].copy()
    for n, c in zip(names, cnames, strict=True):
        l2[c] = _canon(l2[n])
        r2[c] = _canon(r2[n])
    l2 = l2.dropna(subset=cnames)
    r2 = r2.dropna(subset=cnames)
    if l2.empty or r2.empty:
        return None
    l2 = l2.reset_index(drop=True).reset_index(names="__lid")
    r2 = r2.reset_index(drop=True).reset_index(names="__rid")
    m = l2.merge(r2, on=cnames, suffixes=("_l", "_r"))
    if m.empty:
        return None
    lsel = l2[l2["__lid"].isin(m["__lid"])]
    rsel = r2[r2["__rid"].isin(m["__rid"])]
    m = m.sort_values("n_l", ascending=False, kind="stable").head(sample)
    lcols = [f"{n}_l" for n in names]
    rcols = [f"{n}_r" for n in names]
    examples = [(_pick(row, lcols), _pick(row, rcols)) for _, row in m.iterrows()]
    return NearMiss(
        left_keys=int(len(lsel)),
        left_rows=int(lsel["n_l"].sum()),
        right_keys=int(len(rsel)),
        right_rows=int(rsel["n_r"].sum()),
        examples=examples,
    )


def _check_fraction(name: str, value: float | None) -> None:
    if value is not None and not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be between 0 and 1, got {value!r}.")


# ------------------------------------------------------------------ public API
def audit_merge(
    left: pd.DataFrame,
    right: pd.DataFrame,
    *,
    on: Keys = None,
    how: How = "inner",
    left_on: Keys = None,
    right_on: Keys = None,
    validate: str | None = None,
    max_row_growth: float | None = None,
    min_left_match: float | None = None,
    min_right_match: float | None = None,
    sample: int = 5,
) -> MergeReport:
    """Audit a merge *without performing it*.

    Parameters
    ----------
    left, right:
        DataFrames to be merged.
    on, left_on, right_on:
        Key column(s), exactly as in :func:`pandas.merge`. If none are given,
        the common columns are used (also like pandas).
    how:
        ``"inner"``, ``"left"``, ``"right"`` or ``"outer"``. Used to predict
        the output row count.
    validate:
        Expected relationship: ``"1:1"``, ``"1:m"``, ``"m:1"`` or ``"m:m"``
        (pandas' long spellings such as ``"many_to_one"`` work too).
        A violation is reported as an error.
    max_row_growth:
        Maximum allowed ``output rows / left rows``. ``1.0`` means
        "this merge must not add rows" - the classic lookup-join guarantee.
    min_left_match, min_right_match:
        Minimum fraction (0-1) of rows on each side that must find a match.
        ``min_left_match=1.0`` means every left row must match.
    sample:
        How many example keys to keep for unmatched / duplicated keys.

    Returns
    -------
    MergeReport
    """
    if not isinstance(left, pd.DataFrame) or not isinstance(right, pd.DataFrame):
        raise TypeError("left and right must be pandas DataFrames.")
    if how not in _HOWS:
        raise ValueError(f"how must be one of {_HOWS}, got {how!r}.")
    if validate is not None:
        if validate not in _VALIDATE_ALIASES:
            raise ValueError(
                f"validate must be one of {sorted(_VALIDATE_ALIASES)}, got {validate!r}."
            )
        validate = _VALIDATE_ALIASES[validate]
    _check_fraction("min_left_match", min_left_match)
    _check_fraction("min_right_match", min_right_match)
    if max_row_growth is not None and max_row_growth < 0:
        raise ValueError("max_row_growth must be >= 0.")

    lk, rk = _resolve_keys(left, right, on, left_on, right_on)
    names = [f"__k{i}" for i in range(len(lk))]
    issues: list[Issue] = []

    # ---------------------------------------------------------- key dtypes
    key_dtypes: list[tuple[str, str]] = []
    run_near_miss = False
    for a, b in zip(lk, rk, strict=True):
        ls, rs = left[a], right[b]
        key_dtypes.append((str(ls.dtype), str(rs.dtype)))
        ka, kb = _kind(ls), _kind(rs)
        label = repr(a) if a == b else f"{a!r}/{b!r}"
        if "string" in (ka, kb) or "mixed" in (ka, kb) or (ka != kb):
            run_near_miss = True
        for side, k, col in (("left", ka, a), ("right", kb, b)):
            if k == "mixed":
                issues.append(Issue(
                    "warning", "mixed_key_types",
                    f"{side} key {col!r} mixes value types (e.g. numbers and "
                    "strings); equal-looking values may not match.",
                ))
            if k == "empty" and len(ls if side == "left" else rs):
                issues.append(Issue(
                    "warning", "all_null_key",
                    f"{side} key {col!r} contains only nulls.",
                ))
        if {ka, kb} == {"integer", "float"}:
            issues.append(Issue(
                "info", "int_float_keys",
                f"key {label} is integer on one side and float on the other "
                f"({ls.dtype} vs {rs.dtype}); floats that are not whole numbers "
                "will never match.",
            ))
        elif ka != kb and "empty" not in (ka, kb) and "mixed" not in (ka, kb) \
                and not ({ka, kb} <= _NUMERIC):
            issues.append(Issue(
                "warning", "key_type_mismatch",
                f"key {label} is {ka} ({ls.dtype}) on the left but {kb} "
                f"({rs.dtype}) on the right.",
            ))

    # ---------------------------------------------------------- key counts
    lc = _key_counts(left, lk, names)
    rc = _key_counts(right, rk, names)
    l_null = left[lk].isna().any(axis=1)
    r_null = right[rk].isna().any(axis=1)

    joined: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame] | None
    merge_error: str | None = None
    try:
        # Two left joins instead of one outer join: outer joins always sort the
        # keys, which dominates runtime on millions of distinct keys.
        lcr = lc.rename(columns={"n": "n_l"})
        rcr = rc.rename(columns={"n": "n_r"})
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # pandas' own int/float notice
            jl = lcr.merge(rcr, on=names, how="left", indicator=True, sort=False)
            jr = rcr.merge(lcr[names], on=names, how="left", indicator=True, sort=False)
        joined = (
            jl[jl["_merge"] == "both"],
            jl[jl["_merge"] == "left_only"],
            jr[jr["_merge"] == "left_only"],
        )
    except (ValueError, TypeError) as exc:
        joined = None
        merge_error = str(exc)
        for i in reversed(range(len(lk))):  # reversed so __k1 doesn't clobber __k10
            label = repr(lk[i]) if lk[i] == rk[i] else f"{lk[i]!r}/{rk[i]!r}"
            merge_error = merge_error.replace(f"'{names[i]}'", label)
        issues.append(Issue(
            "error", "incompatible_key_dtypes",
            f"pandas will refuse this merge: {merge_error}",
        ))
        run_near_miss = True

    def dup_info(counts: pd.DataFrame) -> tuple[int, int, pd.DataFrame]:
        d = counts[counts["n"] > 1]
        return int(len(d)), int(d["n"].sum()), d

    l_dups, l_dup_rows, l_dup_frame = dup_info(lc)
    r_dups, r_dup_rows, r_dup_frame = dup_info(rc)

    if joined is not None:
        both, lonly, ronly = joined
        matched_pairs = int((both["n_l"] * both["n_r"]).sum())
        l_unmatched_rows = int(lonly["n_l"].sum())
        r_unmatched_rows = int(ronly["n_r"].sum())
        expected = {
            "inner": matched_pairs,
            "left": matched_pairs + l_unmatched_rows,
            "right": matched_pairs + r_unmatched_rows,
            "outer": matched_pairs + l_unmatched_rows + r_unmatched_rows,
        }[how]
        mm = both[(both["n_l"] > 1) & (both["n_r"] > 1)]
        null_mask = both[names].isna().any(axis=1)
        null_match_rows = int((both.loc[null_mask, "n_l"] * both.loc[null_mask, "n_r"]).sum())
        l_matched = int(both["n_l"].sum())
        r_matched = int(both["n_r"].sum())
        lu = lonly[names + ["n_l"]]
        ru = ronly[names + ["n_r"]]
        l_unmatched_keys, r_unmatched_keys = int(len(lonly)), int(len(ronly))
        l_unmatched_sample = _rename_sample(lonly, names, lk, "n_l", sample)
        r_unmatched_sample = _rename_sample(ronly, names, rk, "n_r", sample)
        many_to_many_keys = int(len(mm))
    else:
        expected = None
        null_match_rows = 0
        l_matched = r_matched = None
        lu = lc.rename(columns={"n": "n_l"})
        ru = rc.rename(columns={"n": "n_r"})
        l_unmatched_rows = r_unmatched_rows = None
        l_unmatched_keys = r_unmatched_keys = None
        l_unmatched_sample = _rename_sample(lu, names, lk, "n_l", sample)
        r_unmatched_sample = _rename_sample(ru, names, rk, "n_r", sample)
        many_to_many_keys = 0

    left_stats = SideStats(
        rows=len(left),
        distinct_keys=int(len(lc)),
        duplicate_keys=l_dups,
        rows_in_duplicate_keys=l_dup_rows,
        null_key_rows=int(l_null.sum()),
        matched_rows=l_matched,
        unmatched_rows=l_unmatched_rows,
        unmatched_keys=l_unmatched_keys,
        unmatched_sample=l_unmatched_sample,
        duplicate_sample=_rename_sample(l_dup_frame, names, lk, "n", sample),
    )
    right_stats = SideStats(
        rows=len(right),
        distinct_keys=int(len(rc)),
        duplicate_keys=r_dups,
        rows_in_duplicate_keys=r_dup_rows,
        null_key_rows=int(r_null.sum()),
        matched_rows=r_matched,
        unmatched_rows=r_unmatched_rows,
        unmatched_keys=r_unmatched_keys,
        unmatched_sample=r_unmatched_sample,
        duplicate_sample=_rename_sample(r_dup_frame, names, rk, "n", sample),
    )
    relationship = f"{'1' if l_dups == 0 else 'm'}:{'1' if r_dups == 0 else 'm'}"

    # ------------------------------------------------------- data findings
    if many_to_many_keys:
        issues.append(Issue(
            "warning", "many_to_many",
            f"{many_to_many_keys:,} key(s) are duplicated on BOTH sides and will "
            "produce a cartesian product of rows.",
        ))
    if null_match_rows:
        issues.append(Issue(
            "warning", "null_keys_match",
            f"null keys exist on both sides; pandas matches NaN to NaN, producing "
            f"{null_match_rows:,} output row(s) joined on missing keys.",
        ))
    elif left_stats.null_key_rows or right_stats.null_key_rows:
        issues.append(Issue(
            "info", "null_keys",
            f"null keys: {left_stats.null_key_rows:,} left row(s), "
            f"{right_stats.null_key_rows:,} right row(s).",
        ))
    for side, stats in (("left", left_stats), ("right", right_stats)):
        if stats.duplicate_keys:
            issues.append(Issue(
                "info", f"duplicate_keys_{side}",
                f"{stats.duplicate_keys:,} key(s) repeat on the {side} "
                f"({stats.rows_in_duplicate_keys:,} rows), e.g. "
                f"{_key_repr(stats.duplicate_sample)}.",
            ))
        if stats.unmatched_rows:
            issues.append(Issue(
                "info", f"unmatched_{side}",
                f"{stats.unmatched_rows:,} {side} row(s) "
                f"({1 - (stats.match_rate or 0):.1%}) have no match, e.g. "
                f"{_key_repr(stats.unmatched_sample)}.",
            ))

    near_miss = _near_miss(lu, ru, names, sample) if run_near_miss else None
    if near_miss is not None:
        ex = ", ".join(f"{a!r} ~ {b!r}" for a, b in near_miss.examples[:3])
        issues.append(Issue(
            "warning", "near_miss_keys",
            f"{near_miss.left_keys:,} unmatched left key(s) ({near_miss.left_rows:,} "
            "rows) would match after normalising whitespace/case/number formatting, "
            f"e.g. {ex}.",
        ))

    pairs_same = {a for a, b in zip(lk, rk, strict=True) if a == b}
    collisions = [c for c in left.columns if c in set(right.columns) and c not in pairs_same]
    if collisions:
        issues.append(Issue(
            "info", "column_collision",
            f"{len(collisions)} non-key column(s) exist on both sides and will get "
            f"suffixes: {collisions[:5]!r}{' ...' if len(collisions) > 5 else ''}.",
        ))

    # -------------------------------------------------------- expectations
    if validate is not None:
        need_left_unique = validate in ("1:1", "1:m")
        need_right_unique = validate in ("1:1", "m:1")
        if need_left_unique and l_dups:
            issues.append(Issue(
                "error", "validate_failed",
                f"expected {validate} but left has {l_dups:,} duplicated key(s), e.g. "
                f"{_key_repr(left_stats.duplicate_sample)}.",
            ))
        if need_right_unique and r_dups:
            issues.append(Issue(
                "error", "validate_failed",
                f"expected {validate} but right has {r_dups:,} duplicated key(s), e.g. "
                f"{_key_repr(right_stats.duplicate_sample)}.",
            ))
    if max_row_growth is not None and expected is not None and len(left):
        growth = expected / len(left)
        if growth > max_row_growth + 1e-12:
            issues.append(Issue(
                "error", "row_growth_exceeded",
                f"merge would produce {expected:,} rows from {len(left):,} left rows "
                f"({growth:.3f}x), above max_row_growth={max_row_growth}.",
            ))
    for side, stats, limit in (("left", left_stats, min_left_match),
                               ("right", right_stats, min_right_match)):
        rate = stats.match_rate
        if limit is not None and rate is not None and rate + 1e-12 < limit:
            issues.append(Issue(
                "error", f"min_{side}_match_failed",
                f"only {rate:.2%} of {side} rows match; required {limit:.2%}. "
                f"Unmatched e.g. {_key_repr(stats.unmatched_sample)}.",
            ))

    return MergeReport(
        how=how,
        left_on=lk,
        right_on=rk,
        left=left_stats,
        right=right_stats,
        expected_rows=expected,
        relationship=relationship,
        many_to_many_keys=many_to_many_keys,
        null_key_match_rows=null_match_rows,
        near_miss=near_miss,
        column_collisions=collisions,
        key_dtypes=key_dtypes,
        issues=issues,
    )


def safe_merge(
    left: pd.DataFrame,
    right: pd.DataFrame,
    *,
    on: Keys = None,
    how: How = "inner",
    left_on: Keys = None,
    right_on: Keys = None,
    validate: str | None = None,
    max_row_growth: float | None = None,
    min_left_match: float | None = None,
    min_right_match: float | None = None,
    strict: bool = False,
    warn: bool = True,
    return_report: bool = False,
    **merge_kwargs: Any,
) -> pd.DataFrame | tuple[pd.DataFrame, MergeReport]:
    """Audit a merge, then perform it only if it passes.

    Takes the same arguments as :func:`audit_merge`, plus:

    strict:
        Also fail on warning-level issues (many-to-many keys, NaN-to-NaN
        matches, near-miss keys, mixed key types ...).
    warn:
        Emit a :class:`MergeAuditWarning` for each warning-level issue when
        not ``strict``.
    return_report:
        Return ``(merged, report)`` instead of just the merged frame.
    **merge_kwargs:
        Passed straight to :func:`pandas.merge` (``suffixes``, ``indicator``,
        ``sort`` ...).

    Raises
    ------
    MergeAuditError
        If the audit finds errors (or warnings with ``strict=True``).
    """
    for bad in ("left_index", "right_index"):
        if merge_kwargs.get(bad):
            raise TypeError(f"{bad}=True is not supported; reset_index() first.")
    report = audit_merge(
        left, right, on=on, how=how, left_on=left_on, right_on=right_on,
        validate=validate, max_row_growth=max_row_growth,
        min_left_match=min_left_match, min_right_match=min_right_match,
    )
    failing = report.errors + (report.warnings if strict else [])
    if failing:
        raise MergeAuditError(report, failing)
    if warn:
        for issue in report.warnings:
            warnings.warn(f"{issue.code}: {issue.message}", MergeAuditWarning, stacklevel=2)
    if left_on is None and right_on is None:
        merge_kwargs["on"] = report.left_on
    else:
        merge_kwargs["left_on"] = report.left_on
        merge_kwargs["right_on"] = report.right_on
    merged = pd.merge(left, right, how=how, **merge_kwargs)
    return (merged, report) if return_report else merged
