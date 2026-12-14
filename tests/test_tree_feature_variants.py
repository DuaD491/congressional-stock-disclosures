"""Contract tests for the tree-appropriate ("tweaked") feature frames.

These lock the behaviour that distinguishes the tweaked arm from the control
arms: native categorical dtype, train-fixed categories (no test leakage),
zero-inflation flags, de-duplicated numerics, and no standardization.
"""
import numpy as np
import pandas as pd
import pytest

from committee_sector_features import COMMITTEE_CATEGORICAL_COLS
from ml_core.feature_config import BASE_NUMERIC_COLS, MOMENTUM_SEPARATE_COLS
from ml_core.gnb_features import (
    GNB_DROP_REDUNDANT_NUMERIC,
    GNB_ZERO_INFLATED_COUNT_COLS,
)
from ml_core.tree_features import TREE_CATEGORICAL_COLS, build_tree_tweaked_frames


def _synthetic_frame(n: int, *, months, level_values, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    data = {}
    for col in [*BASE_NUMERIC_COLS, *MOMENTUM_SEPARATE_COLS]:
        # Non-negative for the count/size features so zero-flags are well-defined.
        data[col] = np.abs(rng.normal(size=n)).round(3)
    data["filed_month"] = months
    data["committee_sector_match_level"] = level_values
    return pd.DataFrame(data)


def _splits():
    train = _synthetic_frame(
        40, months=np.tile([1, 2, 3, 4], 10), level_values=np.tile(["none", "low"], 20), seed=1
    )
    val = _synthetic_frame(
        12, months=np.tile([1, 2, 3], 4), level_values=np.tile(["none", "low"], 6), seed=2
    )
    # Test carries an UNSEEN month (11) and an unseen level ("high").
    test = _synthetic_frame(
        12, months=np.tile([1, 2, 11], 4), level_values=np.tile(["none", "high"], 6), seed=3
    )
    return train, val, test


def test_categoricals_are_native_category_dtype():
    train_x, val_x, test_x, feats, cats = build_tree_tweaked_frames(*_splits())
    assert set(cats) == set(TREE_CATEGORICAL_COLS)
    for frame in (train_x, val_x, test_x):
        for col in TREE_CATEGORICAL_COLS:
            assert isinstance(frame[col].dtype, pd.CategoricalDtype)
    # committee level is KEPT (not dropped as it is in the GNB decorrelated arm).
    assert COMMITTEE_CATEGORICAL_COLS[0] in cats


def test_categories_fixed_from_train_unseen_becomes_nan():
    train_x, val_x, test_x, feats, cats = build_tree_tweaked_frames(*_splits())
    # Unseen test month 11 and level "high" are not train categories -> NaN.
    assert 11 not in set(train_x["filed_month"].cat.categories)
    assert test_x["filed_month"].isna().any()
    assert "high" not in set(train_x["committee_sector_match_level"].cat.categories)
    assert test_x["committee_sector_match_level"].isna().any()


def test_redundant_numerics_dropped_and_zero_flags_added():
    train_x, _v, _t, feats, _c = build_tree_tweaked_frames(*_splits())
    for col in GNB_DROP_REDUNDANT_NUMERIC:
        assert col not in feats
    for col in GNB_ZERO_INFLATED_COUNT_COLS:
        if col not in GNB_DROP_REDUNDANT_NUMERIC:
            assert f"{col}_nonzero" in feats


def test_zero_flag_semantics_and_no_standardization():
    train, val, test = _splits()
    # Inject a zero and a NaN into a zero-inflated count column.
    col = "ticker_prior_trades_1y"
    train.loc[0, col] = 0.0
    train.loc[1, col] = 5.0
    train.loc[2, col] = np.nan
    train_x, _v, _t, feats, _c = build_tree_tweaked_frames(train, val, test)
    flag = f"{col}_nonzero"
    assert train_x[flag].iloc[0] == 0.0
    assert train_x[flag].iloc[1] == 1.0
    assert np.isnan(train_x[flag].iloc[2])
    # Numeric kept on natural scale: value 5.0 survives unchanged (no z-score).
    assert train_x[col].iloc[1] == pytest.approx(5.0)


def test_negative_count_raises():
    train, val, test = _splits()
    train.loc[0, "ticker_prior_trades_1y"] = -1.0
    with pytest.raises(ValueError):
        build_tree_tweaked_frames(train, val, test)
