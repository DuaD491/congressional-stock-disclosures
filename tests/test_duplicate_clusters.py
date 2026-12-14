"""Tests for the duplicate/cluster diagnostic (read-only field statistics)."""
import pandas as pd
import pytest

from duplicate_cluster_diagnostic import (
    cluster_stats,
    collapse_sensitivity,
    yearly_multi_share,
)


def _frame() -> pd.DataFrame:
    # AAA/2022-01-05: politician P1 has TWO rows (one filing, two transactions)
    # and politician P2 one row -> politician-level cluster of 2, ticker-level 3.
    # BBB rows are singletons at both levels.
    return pd.DataFrame(
        {
            "name": ["P1", "P1", "P2", "P3", "P3"],
            "ticker_normalized": ["AAA", "AAA", "AAA", "BBB", "BBB"],
            "filed_date": [
                "2022-01-05", "2022-01-05", "2022-01-05",
                "2022-03-01", "2023-03-01",
            ],
            "year": [2022, 2022, 2022, 2022, 2023],
            "excess_return_20d": [0.10, 0.20, -0.10, 0.05, 0.0],
            "label_excess_20d": [1, 1, 0, 1, 0],
        }
    )


def test_cluster_stats_counts_multi_row_clusters():
    stats = cluster_stats(_frame(), ["name", "ticker_normalized", "filed_date"])

    assert stats["rows"] == 5
    assert stats["clusters"] == 4          # (P1,AAA), (P2,AAA), (P3,BBB) x2 dates
    assert stats["multi_row_clusters"] == 1
    assert stats["rows_in_multi_row_clusters"] == 2
    assert stats["share_rows_in_multi_row_clusters"] == pytest.approx(0.4)
    assert stats["max_cluster_size"] == 2


def test_ticker_date_level_groups_across_politicians():
    stats = cluster_stats(_frame(), ["ticker_normalized", "filed_date"])

    assert stats["clusters"] == 3          # AAA day (3 rows) + two BBB days
    assert stats["rows_in_multi_row_clusters"] == 3
    assert stats["max_cluster_size"] == 3


def test_collapse_sensitivity_uses_cluster_means():
    sens = collapse_sensitivity(_frame(), ["name", "ticker_normalized", "filed_date"])

    assert sens["raw_rows"] == 5
    assert sens["collapsed_rows"] == 4
    assert sens["raw_mean_excess"] == pytest.approx(0.05)
    # collapsed: P1 cluster mean 0.15, then -0.10, 0.05, 0.0 -> mean 0.025
    assert sens["collapsed_mean_excess"] == pytest.approx(0.025)
    # labels: P1 cluster mean 1.0, then 0, 1, 0 -> rate 0.5
    assert sens["collapsed_label_rate"] == pytest.approx(0.5)


def test_yearly_multi_share_is_per_year():
    yearly = yearly_multi_share(
        _frame(), ["name", "ticker_normalized", "filed_date"]
    ).set_index("year")

    assert yearly.loc[2022, "rows"] == 4
    assert yearly.loc[2022, "share_rows_in_multi_row_clusters"] == pytest.approx(0.5)
    assert yearly.loc[2023, "share_rows_in_multi_row_clusters"] == 0.0
