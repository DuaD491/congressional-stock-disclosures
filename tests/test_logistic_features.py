"""Tests for the tailored Logistic L2 feature matrix."""

import numpy as np
import pandas as pd
import pytest

from ml_core.design import build_design_matrices
from ml_core.event_frame import ensure_feature_columns
from ml_core.logistic_features import (
    LOGISTIC_DROP_REDUNDANT_NUMERIC,
    apply_logistic_transforms,
    build_logistic_design_matrices,
)


def _frame(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(
        {
            "filed_date": pd.Timestamp("2020-01-01")
            + pd.to_timedelta(rng.integers(0, 365, n), unit="D"),
            "chamber": "House",
            "disclosure_delay_days": rng.integers(0, 80, n).astype(float),
            "trade_size_mid_usd": rng.lognormal(10, 1.2, n),
            "pre_5d_return": rng.normal(0, 0.03, n),
            "pre_20d_return": rng.normal(0, 0.06, n),
            "ticker_prior_trades_1y": rng.integers(0, 50, n).astype(float),
            "politician_prior_known_trades_disclosure": rng.integers(0, 100, n).astype(float),
            "politician_skill_score_disclosure": rng.uniform(0.3, 0.7, n),
            "politician_prior_known_trades_trade": rng.integers(0, 100, n).astype(float),
            "politician_skill_score_trade": rng.uniform(0.3, 0.7, n),
            "co_trade_count_5d_public_known": rng.integers(0, 8, n).astype(float),
            "active_committee_count_trade_date": rng.integers(0, 8, n).astype(float),
            "committee_sector_match_count": rng.integers(0, 4, n).astype(float),
            "has_committee_sector_match": rng.integers(0, 2, n).astype(float),
            "committee_sector_match_level": rng.choice(["none", "partial", "strong"], n),
            "vix_trade_level": rng.uniform(10, 40, n),
            "vix_trade_pre_5d_change": rng.normal(0, 0.1, n),
            "vix_trade_pre_20d_change": rng.normal(0, 0.2, n),
            "vix_disclosure_level": rng.uniform(10, 40, n),
            "excess_mom_5d": rng.normal(0, 0.03, n),
            "excess_mom_20d": rng.normal(0, 0.06, n),
            "excess_mom_60d": rng.normal(0, 0.09, n),
            "excess_mom_120d": rng.normal(0, 0.12, n),
        }
    )
    return ensure_feature_columns(frame)


def test_tailored_matrix_drops_redundancy_and_uses_cyclical_month():
    train, val, test = _frame(150, 1), _frame(40, 2), _frame(40, 3)
    generic_x, _, _, _ = build_design_matrices(
        train, val, test, feature_mode="separate_momentum"
    )
    tailored_x, _, _, tailored_names = build_logistic_design_matrices(
        train, val, test
    )

    assert tailored_x.shape[1] == len(tailored_names)
    assert tailored_x.shape[1] < generic_x.shape[1] - 1
    assert "filed_month_sin" in tailored_names
    assert "filed_month_cos" in tailored_names
    assert not any(
        name.startswith("filed_month_")
        and name not in {"filed_month_sin", "filed_month_cos"}
        for name in tailored_names
    )
    assert not (set(LOGISTIC_DROP_REDUNDANT_NUMERIC) & set(tailored_names))


def test_tailored_standardization_uses_training_statistics_only():
    train, val, test = _frame(150, 4), _frame(40, 5), _frame(40, 6)
    base_train, _, _, names = build_logistic_design_matrices(train, val, test)

    changed_val = val.copy()
    changed_val["trade_size_mid_usd"] = 1e15
    changed_test = test.copy()
    changed_test["disclosure_delay_days"] = 1e8
    changed_train, _, _, changed_names = build_logistic_design_matrices(
        train, changed_val, changed_test
    )

    assert names == changed_names
    np.testing.assert_allclose(base_train, changed_train)


def test_tailored_log1p_rejects_negative_nonnegative_feature():
    frame = _frame(20, 7)
    frame.loc[frame.index[0], "ticker_prior_trades_1y"] = -1
    with pytest.raises(ValueError, match="ticker_prior_trades_1y contains 1 negative"):
        apply_logistic_transforms(frame)


def test_cyclical_month_places_december_next_to_january():
    frame = _frame(2, 8)
    frame["filed_month"] = ["12", "1"]
    transformed = apply_logistic_transforms(frame)
    december = transformed.loc[
        frame.index[0], ["filed_month_sin", "filed_month_cos"]
    ].to_numpy(float)
    january = transformed.loc[
        frame.index[1], ["filed_month_sin", "filed_month_cos"]
    ].to_numpy(float)
    assert np.linalg.norm(december - january) < 0.6


def test_reference_one_hot_handles_eval_only_category_without_schema_change():
    train, val, test = _frame(100, 9), _frame(20, 10), _frame(20, 11)
    train["committee_sector_match_level"] = "none"
    val["committee_sector_match_level"] = "future_category"
    train_x, val_x, test_x, names = build_logistic_design_matrices(
        train, val, test
    )
    assert train_x.shape[1] == val_x.shape[1] == test_x.shape[1] == len(names)
    unseen = names.index("committee_sector_match_level___UNSEEN__")
    assert np.all(train_x[:, unseen] == 0)
    assert np.all(val_x[:, unseen] == 1)
