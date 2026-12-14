import numpy as np
import pandas as pd
import pytest

import compare_gnb_feature_variants as comparison
from compare_gnb_feature_variants import (
    _reference_percentiles,
    attach_nested_baseline_portfolio,
    summarize_fixed,
    summarize_nested,
)


def _portfolio_row(year: int, variant: str, excess: float, auc: float) -> dict[str, object]:
    return {
        "test_year": year,
        "variant": variant,
        "test_auc": auc,
        "test_top_decile_precision": 0.55,
        "test_top_decile_excess": excess / 2,
        "portfolio_total_return": excess + 0.05,
        "spy_monthly_dca_return": 0.05,
        "portfolio_excess_vs_monthly_spy": excess,
        "portfolio_excess_vs_trade_matched_spy": excess + 0.01,
        "orders_filled": 10,
    }


def test_fixed_summary_reports_deltas_against_baseline():
    rows = [
        _portfolio_row(2022, "baseline", 0.10, 0.51),
        _portfolio_row(2023, "baseline", 0.20, 0.53),
        _portfolio_row(2022, "log1p", 0.12, 0.54),
        _portfolio_row(2023, "log1p", 0.24, 0.56),
    ]
    summary = summarize_fixed(pd.DataFrame(rows)).set_index("variant")
    assert summary.loc["baseline", "delta_mean_test_auc_vs_baseline"] == pytest.approx(0.0)
    assert summary.loc["log1p", "delta_mean_test_auc_vs_baseline"] == pytest.approx(0.03)
    assert summary.loc["log1p", "delta_mean_portfolio_excess_monthly_vs_baseline"] == pytest.approx(0.03)
    assert summary.loc["log1p", "positive_portfolio_years"] == 2


def test_nested_summary_keeps_refit_metrics_separate_from_portfolio_metrics():
    selected = pd.DataFrame(
        [
            {
                "outer_test_year": 2022,
                "baseline_refit_test_auc": 0.55,
                "nested_refit_test_auc": 0.60,
                "baseline_refit_test_top_decile_precision": 0.60,
                "nested_refit_test_top_decile_precision": 0.70,
                "baseline_refit_test_top_decile_excess": 0.02,
                "nested_refit_test_top_decile_excess": 0.04,
                "portfolio_total_return": 0.15,
                "spy_monthly_dca_return": 0.05,
                "portfolio_excess_vs_monthly_spy": 0.10,
                "portfolio_excess_vs_trade_matched_spy": 0.08,
                "baseline_portfolio_return": 0.13,
                "baseline_portfolio_excess_monthly": 0.08,
                "delta_portfolio_excess_monthly_vs_baseline": 0.02,
            },
            {
                "outer_test_year": 2023,
                "baseline_refit_test_auc": 0.52,
                "nested_refit_test_auc": 0.50,
                "baseline_refit_test_top_decile_precision": 0.55,
                "nested_refit_test_top_decile_precision": 0.50,
                "baseline_refit_test_top_decile_excess": -0.01,
                "nested_refit_test_top_decile_excess": -0.02,
                "portfolio_total_return": 0.03,
                "spy_monthly_dca_return": 0.05,
                "portfolio_excess_vs_monthly_spy": -0.02,
                "portfolio_excess_vs_trade_matched_spy": -0.01,
                "baseline_portfolio_return": 0.04,
                "baseline_portfolio_excess_monthly": -0.01,
                "delta_portfolio_excess_monthly_vs_baseline": -0.01,
            },
        ]
    )
    summary = summarize_nested(selected).iloc[0]
    assert summary["mean_nested_refit_auc"] == pytest.approx(0.55)
    assert summary["mean_nested_refit_top_decile_excess"] == pytest.approx(0.01)
    assert summary["mean_portfolio_excess_monthly"] == pytest.approx(0.04)
    assert summary["delta_mean_portfolio_excess_monthly_vs_baseline"] == pytest.approx(0.005)
    assert summary["positive_nested_refit_top_decile_years"] == 1
    assert summary["positive_portfolio_years"] == 1


def test_attach_nested_baseline_portfolio_matches_by_year():
    selected = pd.DataFrame(
        [
            {
                "outer_test_year": 2022,
                "portfolio_total_return": 0.15,
                "portfolio_excess_vs_monthly_spy": 0.10,
                "portfolio_excess_vs_trade_matched_spy": 0.08,
            }
        ]
    )
    fixed = pd.DataFrame(
        [
            _portfolio_row(2022, "baseline", 0.07, 0.51),
            _portfolio_row(2022, "log1p", 0.12, 0.54),
        ]
    )
    merged = attach_nested_baseline_portfolio(selected, fixed).iloc[0]
    assert merged["baseline_portfolio_return"] == pytest.approx(0.12)
    assert merged["delta_portfolio_excess_monthly_vs_baseline"] == pytest.approx(0.03)


def test_two_way_score_ensemble_averages_component_probabilities(monkeypatch):
    fit = pd.DataFrame({"label_excess_20d": [0, 1]})
    evaluation = pd.DataFrame(
        {
            "label_excess_20d": [0, 1],
            "excess_return_20d": [-0.01, 0.02],
        }
    )
    component_scores = {
        "baseline": np.array([0.2, 0.8]),
        "log1p_dup_3_2_2": np.array([0.4, 0.6]),
    }

    original = comparison._fit_two_way

    def dispatch(variant, _fit, _evaluation):
        if variant in component_scores:
            return component_scores[variant], {}, 7
        return original(variant, _fit, _evaluation)

    monkeypatch.setattr(comparison, "_fit_two_way", dispatch)
    scores, metrics, feature_count = original(
        "ensemble_baseline_dup_3_2_2", fit, evaluation
    )

    assert scores == pytest.approx([0.3, 0.7])
    assert metrics["auc"] == pytest.approx(1.0)
    assert feature_count == 14


def test_three_way_score_ensemble_averages_validation_and_test(monkeypatch):
    train = pd.DataFrame({"label_excess_20d": [0, 1]})
    validation = pd.DataFrame(
        {
            "label_excess_20d": [0, 1],
            "excess_return_20d": [-0.02, 0.03],
        }
    )
    test = pd.DataFrame(
        {
            "label_excess_20d": [0, 1],
            "excess_return_20d": [-0.01, 0.04],
        }
    )
    component_results = {
        "baseline": (
            np.array([0.1, 0.7]),
            np.array([0.2, 0.8]),
            {},
            {},
            5,
        ),
        "log1p_dup_3_2_2": (
            np.array([0.3, 0.9]),
            np.array([0.4, 0.6]),
            {},
            {},
            8,
        ),
    }
    original = comparison._fit_three_way

    def dispatch(variant, _train, _validation, _test):
        if variant in component_results:
            return component_results[variant]
        return original(variant, _train, _validation, _test)

    monkeypatch.setattr(comparison, "_fit_three_way", dispatch)
    val_scores, test_scores, val_metrics, test_metrics, feature_count = original(
        "ensemble_baseline_dup_3_2_2", train, validation, test
    )

    assert val_scores == pytest.approx([0.2, 0.8])
    assert test_scores == pytest.approx([0.3, 0.7])
    assert val_metrics["auc"] == pytest.approx(1.0)
    assert test_metrics["auc"] == pytest.approx(1.0)
    assert feature_count == 13


def test_reference_percentiles_use_only_reference_distribution():
    reference = np.array([10.0, 20.0, 30.0, 40.0])
    scores = np.array([5.0, 20.0, 35.0, 100.0])
    assert _reference_percentiles(reference, scores) == pytest.approx(
        [0.0, 0.5, 0.75, 1.0]
    )


def test_rank_ensemble_uses_training_reference_for_validation_and_test(monkeypatch):
    train = pd.DataFrame({"label_excess_20d": [0, 1, 0, 1]})
    validation = pd.DataFrame(
        {
            "label_excess_20d": [0, 1],
            "excess_return_20d": [-0.01, 0.02],
        }
    )
    test = pd.DataFrame(
        {
            "label_excess_20d": [0, 1],
            "excess_return_20d": [-0.02, 0.03],
        }
    )
    component_results = {
        "baseline": (
            np.array([0.0, 1.0, 2.0, 3.0]),
            np.array([0.5, 2.5]),
            np.array([1.5, 4.0]),
            5,
        ),
        "log1p": (
            np.array([10.0, 20.0, 30.0, 40.0]),
            np.array([15.0, 35.0]),
            np.array([25.0, 50.0]),
            6,
        ),
    }

    monkeypatch.setattr(
        comparison,
        "_fit_component_score_sets",
        lambda variant, _train, _validation, _test: component_results[variant],
    )
    val_scores, test_scores, val_metrics, test_metrics, feature_count = (
        comparison._fit_three_way(
            "rank_ensemble_baseline_log1p",
            train,
            validation,
            test,
        )
    )

    assert val_scores == pytest.approx([0.25, 0.75])
    assert test_scores == pytest.approx([0.5, 1.0])
    assert val_metrics["auc"] == pytest.approx(1.0)
    assert test_metrics["auc"] == pytest.approx(1.0)
    assert feature_count == 11
