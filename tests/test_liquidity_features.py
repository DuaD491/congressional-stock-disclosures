"""Point-in-time and source-key tests for the liquidity feature block."""

import numpy as np
import pandas as pd
import pytest

from compare_liquidity_features import correlation_audit
from ml_core.liquidity_features import (
    ADV20_COL,
    LOG_ADV20_COL,
    SIZE_TO_ADV20_COL,
    attach_liquidity_features,
)


def test_adv20_uses_only_sessions_strictly_before_entry_date():
    dates = pd.DatetimeIndex(pd.bdate_range("2022-01-03", periods=21))
    prices = pd.DataFrame(
        {
            "price_source": "historical",
            "ticker_normalized": "AAA",
            "security_id": np.nan,
            "date": dates,
            "close": [10.0] * 20 + [1000.0],
            "volume": [100.0] * 20 + [1_000_000.0],
        }
    )
    events = pd.DataFrame(
        {
            "row_source": ["historical"],
            "ticker_normalized": ["AAA"],
            "security_id": [np.nan],
            "entry_date": [dates[20]],
            "trade_size_mid_usd": [500.0],
        },
        index=[17],
    )

    result = attach_liquidity_features(events, prices)

    assert result.loc[17, "liquidity_price_date"] == dates[19]
    assert result.loc[17, ADV20_COL] == pytest.approx(1000.0)
    assert result.loc[17, LOG_ADV20_COL] == pytest.approx(np.log1p(1000.0))
    assert result.loc[17, SIZE_TO_ADV20_COL] == pytest.approx(0.5)


def test_adv20_requires_twenty_valid_completed_sessions():
    dates = pd.DatetimeIndex(pd.bdate_range("2022-01-03", periods=20))
    prices = pd.DataFrame(
        {
            "price_source": "historical",
            "ticker_normalized": "AAA",
            "security_id": np.nan,
            "date": dates,
            "close": 10.0,
            "volume": 100.0,
        }
    )
    events = pd.DataFrame(
        {
            "row_source": ["historical"],
            "ticker_normalized": ["AAA"],
            "security_id": [np.nan],
            "entry_date": [dates[19]],
            "trade_size_mid_usd": [500.0],
        }
    )

    result = attach_liquidity_features(events, prices)

    assert result.loc[0, "liquidity_observations_20d"] == 19
    assert pd.isna(result.loc[0, ADV20_COL])
    assert pd.isna(result.loc[0, SIZE_TO_ADV20_COL])


def test_historical_ticker_and_live_security_id_do_not_mix():
    dates = pd.DatetimeIndex(pd.bdate_range("2022-01-03", periods=21))
    prices = pd.concat(
        [
            pd.DataFrame(
                {
                    "price_source": "historical",
                    "ticker_normalized": "AAA",
                    "security_id": np.nan,
                    "date": dates,
                    "close": 10.0,
                    "volume": 100.0,
                }
            ),
            pd.DataFrame(
                {
                    "price_source": "live_pipeline",
                    "ticker_normalized": "AAA",
                    "security_id": 42,
                    "date": dates,
                    "close": 10.0,
                    "volume": 1000.0,
                }
            ),
        ],
        ignore_index=True,
    )
    events = pd.DataFrame(
        {
            "row_source": ["historical", "live_pipeline"],
            "ticker_normalized": ["AAA", "AAA"],
            "security_id": [np.nan, 42],
            "entry_date": [dates[20], dates[20]],
            "trade_size_mid_usd": [500.0, 500.0],
        }
    )

    result = attach_liquidity_features(events, prices)

    assert result.loc[0, ADV20_COL] == pytest.approx(1000.0)
    assert result.loc[1, ADV20_COL] == pytest.approx(10000.0)


def test_correlation_precheck_ignores_post_2020_rows():
    rng = np.random.default_rng(4)
    training_rows = 50
    future_rows = 10
    frame = pd.DataFrame(
        {
            "year": [2020] * training_rows + [2021] * future_rows,
            LOG_ADV20_COL: np.r_[
                rng.normal(size=training_rows), np.arange(future_rows)
            ],
            SIZE_TO_ADV20_COL: np.r_[
                rng.normal(size=training_rows), np.arange(future_rows)
            ],
            "trade_size_mid_usd": np.r_[
                rng.normal(size=training_rows), np.arange(future_rows)
            ],
        }
    )
    # The audit expects every current numeric feature; absent columns are
    # supplied as constants and therefore produce NaN correlations.
    from ml_core.feature_config import BASE_NUMERIC_COLS, MOMENTUM_SEPARATE_COLS

    for column in [*BASE_NUMERIC_COLS, *MOMENTUM_SEPARATE_COLS]:
        if column not in frame:
            frame[column] = 0.0

    first, first_summary = correlation_audit(frame)
    changed = frame.copy()
    changed.loc[changed["year"] == 2021, LOG_ADV20_COL] = 1e9
    changed.loc[changed["year"] == 2021, SIZE_TO_ADV20_COL] = -1e9
    second, second_summary = correlation_audit(changed)

    pd.testing.assert_frame_equal(first.reset_index(drop=True), second.reset_index(drop=True))
    assert first_summary == second_summary
