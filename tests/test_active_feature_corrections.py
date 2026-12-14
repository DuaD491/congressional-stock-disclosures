import numpy as np
import pandas as pd
import pytest

from ml_core.active_feature_corrections import (
    apply_active_feature_corrections,
    correction_counts,
)


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "row_source": ["historical", "historical", "live_pipeline"],
            "trade_size_usd": ["$231.65", "$1,001 - $15,000", "$500.00"],
            "trade_size_mid_usd": [np.nan, 8000.5, np.nan],
            "security_yahoo_sector": [None, "Technology", ""],
            "committee_sector_match_level": ["none", "strong", "none"],
            "label_excess_20d": [1, 0, 1],
            "excess_return_20d": [0.03, -0.01, 0.02],
        }
    )


def test_exact_trade_size_fills_only_historical_single_exact_rows():
    before = _frame()
    after = apply_active_feature_corrections(before, variant="exact_trade_size")
    assert after["trade_size_mid_usd"].tolist()[:2] == [231.65, 8000.5]
    assert pd.isna(after["trade_size_mid_usd"].iloc[2])
    assert before["trade_size_mid_usd"].isna().tolist() == [True, False, True]


def test_sector_unknown_is_not_encoded_as_known_no_match():
    after = apply_active_feature_corrections(_frame(), variant="sector_unknown")
    assert after["committee_sector_match_level"].tolist() == [
        "unknown",
        "strong",
        "unknown",
    ]


def test_combined_correction_preserves_targets_and_rows():
    before = _frame()
    after = apply_active_feature_corrections(
        before, variant="exact_trade_size_sector_unknown"
    )
    pd.testing.assert_series_equal(
        before["label_excess_20d"], after["label_excess_20d"]
    )
    pd.testing.assert_series_equal(
        before["excess_return_20d"], after["excess_return_20d"]
    )
    assert correction_counts(before, after) == {
        "rows": 3,
        "trade_size_mid_rows_changed": 1,
        "committee_match_level_rows_changed": 2,
    }


def test_unknown_variant_raises():
    with pytest.raises(ValueError, match="unknown active-feature"):
        apply_active_feature_corrections(_frame(), variant="made_up")
