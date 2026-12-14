"""Tests for selected-trade year-by-month contribution attribution."""

import numpy as np
import pandas as pd
import pytest

from selected_month_contribution_analysis import (
    attribute_selected_months,
    build_parser,
    select_top_quantile,
    summarize_months,
)


def test_parser_accepts_untransformed_gnb_variant():
    args = build_parser().parse_args(["--gnb-variant", "baseline"])
    assert args.gnb_variant == "baseline"


def _test_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "filed_date": [
                "2022-01-05",
                "2022-01-08",
                "2022-02-05",
                "2022-02-08",
            ],
            "label_excess_20d": [1, 0, 1, 0],
            "excess_return_20d": [0.10, -0.02, 0.04, -0.06],
            "forward_return_20d": [0.12, 0.00, 0.05, -0.05],
            "benchmark_return_20d": [0.02, 0.02, 0.01, 0.01],
        }
    )


def test_select_top_quantile_includes_cutoff_ties():
    mask, cutoff = select_top_quantile(np.array([0.1, 0.8, 0.8, 0.2]), 0.5)

    assert cutoff == pytest.approx(0.5)
    assert mask.tolist() == [False, True, True, False]


def test_month_contributions_reproduce_selected_annual_excess():
    monthly, yearly = attribute_selected_months(
        _test_frame(),
        np.array([0.9, 0.1, 0.8, 0.2]),
        test_year=2022,
        quantile=0.5,
    )

    assert yearly["selected_rows"] == 2
    assert yearly["selected_mean_excess"] == pytest.approx(0.07)
    assert monthly["total_annual_contribution"].sum() == pytest.approx(0.07)
    assert (
        yearly["calendar_component"] + yearly["selection_component"]
        == pytest.approx(0.07)
    )


def test_selection_lift_uses_same_year_and_month_universe():
    monthly, _yearly = attribute_selected_months(
        _test_frame(),
        np.array([0.9, 0.1, 0.8, 0.2]),
        test_year=2022,
        quantile=0.5,
    )
    january = monthly.set_index("filed_month").loc[1]

    # Selected Jan excess 10%; all January rows average 4%.
    assert january["universe_mean_excess"] == pytest.approx(0.04)
    assert january["selection_lift_vs_same_month"] == pytest.approx(0.06)
    assert january["selection_contribution"] == pytest.approx(0.03)


def test_month_summary_excludes_partial_year():
    rows = pd.DataFrame(
        {
            "test_year": [2025, 2026],
            "filed_month": [1, 1],
            "selected_n": [10, 100],
            "selected_mean_excess": [0.02, -0.50],
            "universe_mean_excess": [0.01, -0.40],
            "selection_lift_vs_same_month": [0.01, -0.10],
            "total_annual_contribution": [0.02, -0.50],
        }
    )

    summary = summarize_months(rows, complete_through_year=2025).iloc[0]

    assert summary["years_present"] == 1
    assert summary["equal_year_mean_selected_excess"] == pytest.approx(0.02)
