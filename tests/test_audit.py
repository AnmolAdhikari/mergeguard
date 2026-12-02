import json
import warnings

import numpy as np
import pandas as pd
import pytest

import mergeguard as mg
from mergeguard import MergeAuditError, MergeAuditWarning


@pytest.fixture
def orders():
    return pd.DataFrame({
        "order_id": [1, 2, 3, 4, 5],
        "customer_id": ["C1", "C2", "C2", "C3", "C4"],
        "amount": [10.0, 20.0, 30.0, 40.0, 50.0],
    })


@pytest.fixture
def customers():
    return pd.DataFrame({
        "customer_id": ["C1", "C2", "C3", "C5"],
        "segment": ["a", "b", "a", "c"],
    })


# ------------------------------------------------------------------ basics
def test_clean_lookup_join(orders, customers):
    r = mg.audit_merge(orders, customers, on="customer_id", how="left", validate="m:1")
    assert r.ok
    assert r.relationship == "m:1"
    assert r.expected_rows == 5
    assert r.row_growth == 1.0
    assert r.left.matched_rows == 4
    assert r.left.unmatched_rows == 1
    assert r.right.unmatched_rows == 1
    assert list(r.left.unmatched_sample["customer_id"]) == ["C4"]
    assert r.has_issue("unmatched_left")
    assert not r.warnings


def test_accessor(orders, customers):
    r = orders.guard.audit(customers, on="customer_id")
    assert isinstance(r, mg.MergeReport)
    out = orders.guard.merge(customers, on="customer_id", how="left")
    pd.testing.assert_frame_equal(out, orders.merge(customers, on="customer_id", how="left"))


def test_infers_common_columns(orders, customers):
    r = mg.audit_merge(orders, customers)
    assert r.left_on == ["customer_id"]


def test_left_on_right_on(orders):
    cust = pd.DataFrame({"cid": ["C1", "C2"], "x": [1, 2]})
    r = mg.audit_merge(orders, cust, left_on="customer_id", right_on="cid", how="inner")
    assert r.expected_rows == 3
    out = mg.safe_merge(orders, cust, left_on="customer_id", right_on="cid")
    assert len(out) == 3 and "cid" in out.columns


# --------------------------------------------------------------- findings
def test_many_to_many_detected():
    a = pd.DataFrame({"k": [1, 1, 2]})
    b = pd.DataFrame({"k": [1, 1, 1, 3]})
    r = mg.audit_merge(a, b, on="k")
    assert r.relationship == "m:m"
    assert r.many_to_many_keys == 1
    assert r.expected_rows == 6
    assert r.has_issue("many_to_many")


def test_null_keys_match_warning():
    a = pd.DataFrame({"k": [1.0, np.nan, np.nan]})
    b = pd.DataFrame({"k": [np.nan, 1.0]})
    r = mg.audit_merge(a, b, on="k")
    assert r.null_key_match_rows == 2
    assert r.has_issue("null_keys_match")
    assert r.expected_rows == len(a.merge(b, on="k"))


def test_null_keys_one_side_is_info_only():
    a = pd.DataFrame({"k": ["x", None]})
    b = pd.DataFrame({"k": ["x"]})
    r = mg.audit_merge(a, b, on="k")
    assert r.has_issue("null_keys") and not r.has_issue("null_keys_match")


def test_near_miss_whitespace_and_case():
    a = pd.DataFrame({"k": ["ABC", "def ", "ghi"]})
    b = pd.DataFrame({"k": ["abc", "DEF", "zzz"]})
    r = mg.audit_merge(a, b, on="k")
    assert r.near_miss is not None
    assert r.near_miss.left_keys == 2
    assert ("def ", "DEF") in r.near_miss.examples
    assert r.has_issue("near_miss_keys")


def test_incompatible_dtypes_is_error_with_near_miss():
    a = pd.DataFrame({"id": [1, 2, 3]})
    b = pd.DataFrame({"id": ["1", "2", "03"]})
    r = mg.audit_merge(a, b, on="id")
    assert not r.ok
    assert r.has_issue("incompatible_key_dtypes")
    assert r.expected_rows is None
    assert "__k0" not in r.errors[0].message
    assert r.near_miss is not None and r.near_miss.left_keys == 3


def test_mixed_key_types_warning():
    a = pd.DataFrame({"k": pd.Series([1, "1", 2], dtype=object)})
    b = pd.DataFrame({"k": pd.Series(["1", "2"], dtype=object)})
    r = mg.audit_merge(a, b, on="k")
    assert r.has_issue("mixed_key_types")
    assert r.expected_rows == len(a.merge(b, on="k"))


def test_column_collision(orders):
    other = pd.DataFrame({"customer_id": ["C1"], "amount": [1.0]})
    r = mg.audit_merge(orders, other, on="customer_id")
    assert r.column_collisions == ["amount"]


def test_multi_key():
    a = pd.DataFrame({"x": [1, 1, 2], "y": ["a", "b", "a"]})
    b = pd.DataFrame({"x": [1, 2, 2], "y": ["a", "a", "a"]})
    r = mg.audit_merge(a, b, on=["x", "y"], how="left")
    assert r.expected_rows == 4
    assert r.relationship == "1:m"
    assert list(r.right.duplicate_sample.columns) == ["x", "y", "rows"]


def test_empty_frames():
    a = pd.DataFrame({"k": pd.Series([], dtype="int64")})
    b = pd.DataFrame({"k": [1, 2]})
    for how in ["inner", "left", "right", "outer"]:
        r = mg.audit_merge(a, b, on="k", how=how)
        assert r.expected_rows == len(a.merge(b, on="k", how=how))
    assert r.row_growth is None


# ------------------------------------------------------------ expectations
def test_validate_failure(orders, customers):
    dup = pd.concat([customers, customers.iloc[[0]]])
    r = mg.audit_merge(orders, dup, on="customer_id", validate="many_to_one")
    assert not r.ok
    assert "C1" in r.errors[0].message


def test_max_row_growth(orders, customers):
    dup = pd.concat([customers, customers.iloc[[1]]])  # C2 twice -> 2 extra rows
    r = mg.audit_merge(orders, dup, on="customer_id", how="left", max_row_growth=1.0)
    assert r.has_issue("row_growth_exceeded")
    ok = mg.audit_merge(orders, dup, on="customer_id", how="left", max_row_growth=1.5)
    assert ok.ok


def test_min_match(orders, customers):
    r = mg.audit_merge(orders, customers, on="customer_id", min_left_match=1.0)
    assert r.has_issue("min_left_match_failed")
    assert mg.audit_merge(orders, customers, on="customer_id", min_left_match=0.8).ok


def test_bad_arguments(orders, customers):
    with pytest.raises(ValueError):
        mg.audit_merge(orders, customers, on="customer_id", how="cross")
    with pytest.raises(ValueError):
        mg.audit_merge(orders, customers, on="customer_id", validate="2:1")
    with pytest.raises(KeyError):
        mg.audit_merge(orders, customers, on="nope")
    with pytest.raises(TypeError):
        mg.audit_merge(orders, customers, on="customer_id", left_on="customer_id")
    with pytest.raises(ValueError):
        mg.audit_merge(orders, customers, on="customer_id", min_left_match=2)


# -------------------------------------------------------------- safe_merge
def test_safe_merge_raises_with_report(orders, customers):
    dup = pd.concat([customers, customers])
    with pytest.raises(MergeAuditError) as info:
        mg.safe_merge(orders, dup, on="customer_id", validate="m:1")
    assert isinstance(info.value.report, mg.MergeReport)
    assert "validate_failed" in str(info.value)


def test_safe_merge_strict_and_warnings():
    a = pd.DataFrame({"k": [1, 1]})
    b = pd.DataFrame({"k": [1, 1]})
    with pytest.warns(MergeAuditWarning, match="many_to_many"):
        out = mg.safe_merge(a, b, on="k")
    assert len(out) == 4
    with pytest.raises(MergeAuditError):
        mg.safe_merge(a, b, on="k", strict=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        mg.safe_merge(a, b, on="k", warn=False)


def test_safe_merge_passes_kwargs_and_returns_report(orders, customers):
    out, report = mg.safe_merge(
        orders, customers, on="customer_id", how="left",
        indicator=True, return_report=True,
    )
    assert "_merge" in out.columns
    assert len(out) == report.expected_rows


def test_safe_merge_rejects_index_merge(orders, customers):
    with pytest.raises(TypeError):
        mg.safe_merge(orders, customers, on="customer_id", left_index=True)


# ---------------------------------------------------------------- output
def test_rendering_and_serialisation(orders, customers):
    r = mg.audit_merge(orders, customers, on="customer_id", how="left")
    text = str(r)
    assert "MergeReport" in text and "unmatched rows" in text
    assert "<table>" in r._repr_html_()
    d = r.to_dict()
    json.dumps(d)
    assert d["expected_rows"] == 5
    assert d["left"]["unmatched_sample"] == [{"customer_id": "C4", "rows": 1}]


def test_raise_for_issues_chainable(orders, customers):
    r = mg.audit_merge(orders, customers, on="customer_id")
    assert r.raise_for_issues() is r
    with pytest.raises(MergeAuditError):
        mg.audit_merge(orders, customers, on="customer_id",
                       min_left_match=1.0).raise_for_issues()
