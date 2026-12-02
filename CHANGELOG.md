# Changelog

## 0.1.0 — unreleased

First release.

- `audit_merge()` predicts the exact output row count of a merge from key counts, without performing it.
- Detects: many-to-many keys, duplicate keys, unmatched keys (with samples), NaN-to-NaN key matches,
  incompatible / mismatched / mixed key dtypes, near-miss keys (whitespace, case, `"42"` vs `42`),
  and column-name collisions.
- Expectations: `validate`, `max_row_growth`, `min_left_match`, `min_right_match`.
- `safe_merge()` audits then merges, raising `MergeAuditError` (with the full report) on failure.
- `df.guard.audit(...)` / `df.guard.merge(...)` DataFrame accessor.
- `MergeReport` renders as text, as HTML in notebooks, and serialises with `to_dict()`.
