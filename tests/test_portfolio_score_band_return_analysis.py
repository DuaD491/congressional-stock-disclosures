"""Tests for q90-q95 versus q95-plus return summaries."""

import pandas as pd
import pytest

from portfolio_score_band_return_analysis import (
    band_differences,
    summarize_bands,
)


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "test_year": [2020, 2020, 2020, 2020],
            "band": ["q90_95", "q90_95", "q95_plus", "q95_plus"],
            "forward_return_20d": [0.02, 0.04, 0.08, 0.10],
            "benchmark_return_20d": [0.01, 0.01, 0.02, 0.02],
            "excess_return_20d": [0.01, 0.03, 0.06, 0.08],
        }
    )


def test_band_summary_calculates_return_statistics():
    result = summarize_bands(_frame(), []).set_index("band")

    assert result.loc["q90_95", "mean_excess_return"] == pytest.approx(0.02)
    assert result.loc["q95_plus", "mean_excess_return"] == pytest.approx(0.07)
    assert result.loc["q95_plus", "beat_spy_rate"] == pytest.approx(1.0)


def test_band_difference_is_q95_plus_minus_q90_95():
    summary = summarize_bands(_frame(), [])
    result = band_differences(summary, []).iloc[0]

    assert result["q90_95_n"] == 2
    assert result["q95_plus_n"] == 2
    assert result["delta_mean_excess_return"] == pytest.approx(0.05)
    assert result["delta_mean_stock_return"] == pytest.approx(0.06)


def test_yearly_difference_keeps_year_identity():
    summary = summarize_bands(_frame(), ["test_year"])
    result = band_differences(summary, ["test_year"])

    assert result["test_year"].tolist() == [2020]
