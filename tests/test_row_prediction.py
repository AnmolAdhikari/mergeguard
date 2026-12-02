"""The predicted row count must always equal what pandas actually produces."""

import numpy as np
import pandas as pd
import pytest

import mergeguard as mg

HOWS = ["inner", "left", "right", "outer"]


def _random_frame(rng, n, keys, with_nulls):
    data = {}
    for k in keys:
        vals = rng.integers(0, 6, size=n).astype(float)
        if with_nulls:
            vals[rng.random(n) < 0.15] = np.nan
        data[k] = vals
    data["v"] = rng.random(n)
    return pd.DataFrame(data)


@pytest.mark.parametrize("seed", range(40))
@pytest.mark.parametrize("how", HOWS)
@pytest.mark.parametrize("keys", [["a"], ["a", "b"]])
def test_expected_rows_numeric(seed, how, keys):
    rng = np.random.default_rng(seed)
    left = _random_frame(rng, int(rng.integers(0, 30)), keys, with_nulls=seed % 2 == 0)
    right = _random_frame(rng, int(rng.integers(0, 30)), keys, with_nulls=seed % 3 == 0)
    report = mg.audit_merge(left, right, on=keys, how=how)
    assert report.expected_rows == len(pd.merge(left, right, on=keys, how=how))


@pytest.mark.parametrize("seed", range(20))
@pytest.mark.parametrize("how", HOWS)
def test_expected_rows_strings_with_none(seed, how):
    rng = np.random.default_rng(seed)
    pool = np.array(["x", "y", "z", "w", None], dtype=object)
    left = pd.DataFrame({"k": rng.choice(pool, 25), "v": 1})
    right = pd.DataFrame({"key": rng.choice(pool, 15), "w": 2})
    report = mg.audit_merge(left, right, left_on="k", right_on="key", how=how)
    actual = pd.merge(left, right, left_on="k", right_on="key", how=how)
    assert report.expected_rows == len(actual)


@pytest.mark.parametrize("how", HOWS)
def test_expected_rows_categorical_and_datetime(how):
    left = pd.DataFrame({
        "c": pd.Categorical(["a", "b", "b", "c"]),
        "d": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-02", None]),
    })
    right = pd.DataFrame({
        "c": pd.Categorical(["b", "b", "c", "d"], categories=list("abcd")),
        "d": pd.to_datetime(["2024-01-02", "2024-01-02", None, "2024-01-05"]),
    })
    report = mg.audit_merge(left, right, on=["c", "d"], how=how)
    assert report.expected_rows == len(pd.merge(left, right, on=["c", "d"], how=how))


def test_int_vs_float_keys_match_like_pandas():
    left = pd.DataFrame({"k": [1, 2, 3]})
    right = pd.DataFrame({"k": [1.0, 2.5, 3.0]})
    report = mg.audit_merge(left, right, on="k")
    assert report.expected_rows == len(left.merge(right, on="k")) == 2
    assert report.has_issue("int_float_keys")
