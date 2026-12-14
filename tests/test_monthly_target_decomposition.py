"""Tests for the descriptive filing-month target decomposition."""

import numpy as np
import pandas as pd
import pytest

from monthly_target_decomposition import (
    month_only_walkforward,
    month_stability,
    prepare_events,
    summarize_groups,
)


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "filed_date": [
                "2019-01-05",
                "2019-02-05",
                "2020-01-05",
                "2020-02-05",
                "2021-01-05",
                "2021-02-05",
            ],
            "ticker_normalized": ["A", "B", "C", "D", "E", "F"],
            "forward_return_20d": [0.10, -0.02, 0.03, 0.01, -0.02, 0.04],
            "benchmark_return_20d": [0.02, -0.05, 0.04, -0.01, -0.04, 0.01],
            "excess_return_20d": [0.08, 0.03, -0.01, 0.02, 0.02, 0.03],
            "label_excess_20d": [1, 1, 0, 1, 1, 1],
        }
    )


def test_prepare_events_verifies_target_and_flags_loss_making_winner():
    frame = prepare_events(_frame())

    feb_2019 = frame.loc[frame["filed_date"] == pd.Timestamp("2019-02-05")].iloc[0]
    assert bool(feb_2019["beat_spy"])
    assert not bool(feb_2019["stock_positive"])
    assert bool(feb_2019["beat_spy_but_lost_money"])


def test_prepare_events_rejects_bad_excess_arithmetic():
    frame = _frame()
    frame.loc[0, "excess_return_20d"] = 0.50

    with pytest.raises(ValueError, match="stock minus SPY"):
        prepare_events(frame)


def test_prepare_events_rejects_bad_label():
    frame = _frame()
    frame.loc[0, "label_excess_20d"] = 0

    with pytest.raises(ValueError, match="not exactly"):
        prepare_events(frame)


def test_month_summary_preserves_stock_minus_spy_identity():
    prepared = prepare_events(_frame())
    summary = summarize_groups(prepared, ["filed_month"])

    assert np.allclose(
        summary["mean_stock_return_20d"] - summary["mean_spy_return_20d"],
        summary["mean_excess_return_20d"],
    )
    feb = summary.set_index("filed_month").loc[2]
    assert feb["beat_spy_but_lost_money_n"] == 1


def test_month_only_walkforward_learns_scores_only_from_prior_years():
    prepared = prepare_events(_frame())
    original = month_only_walkforward(prepared, start_year=2020, end_year=2021)

    changed = prepared.copy()
    changed.loc[changed["year"] == 2021, "beat_spy"] = ~changed.loc[
        changed["year"] == 2021, "beat_spy"
    ]
    changed.loc[changed["year"] == 2021, "label_excess_20d"] = changed.loc[
        changed["year"] == 2021, "beat_spy"
    ].astype(int)
    perturbed = month_only_walkforward(changed, start_year=2020, end_year=2021)

    left = original.set_index("test_year")
    right = perturbed.set_index("test_year")
    assert left.loc[2021, "best_prior_month"] == right.loc[2021, "best_prior_month"]
    assert left.loc[2021, "best_prior_month_train_win_rate"] == pytest.approx(
        right.loc[2021, "best_prior_month_train_win_rate"]
    )


def test_month_stability_counts_positive_years():
    month_year = pd.DataFrame(
        {
            "year": [2020, 2021, 2020, 2021],
            "filed_month": [1, 1, 2, 2],
            "mean_excess_return_20d": [0.02, -0.01, 0.03, 0.04],
            "beat_spy_rate": [0.6, 0.4, 0.7, 0.8],
        }
    )
    result = month_stability(month_year).set_index("filed_month")

    assert result.loc[1, "positive_excess_years"] == 1
    assert result.loc[2, "positive_excess_years"] == 2
