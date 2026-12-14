from __future__ import annotations

import pandas as pd

import compare_all_models_nested_walkforward as comparison
from ml_core.data_canon import (
    CANONICAL_ACTIVE_FEATURE_VARIANT,
    CANONICAL_SAME_CLOSE_TABLES,
    CANONICAL_VIX_TABLE,
)


def test_parser_defaults_to_canonical_inputs_and_2020_2025():
    args = comparison.build_parser().parse_args([])

    assert args.historical_table == CANONICAL_SAME_CLOSE_TABLES["historical"]
    assert args.live_table == CANONICAL_SAME_CLOSE_TABLES["live"]
    assert args.vix_table == CANONICAL_VIX_TABLE
    assert args.active_feature_variant == CANONICAL_ACTIVE_FEATURE_VARIANT
    assert (args.start_test_year, args.end_test_year) == (2020, 2025)


def test_every_outer_model_fits_only_through_y_minus_one(monkeypatch):
    events = pd.DataFrame(
        {
            "year": [2017, 2018, 2019, 2020, 2021],
            "label_excess_20d": [0, 1, 0, 1, 0],
            "excess_return_20d": [-0.1, 0.1, -0.1, 0.1, -0.1],
        }
    )
    inner = pd.DataFrame(
        [
            {
                "inner_validation_year": year,
                "setup": setup,
                "auc": 0.51,
                "top_decile_precision": 0.55,
                "top_decile_excess": 0.02,
            }
            for year in (2018, 2019)
            for setup in ("a", "b")
        ]
    )
    fit_max_years = []

    def fake_prepare(events, *, fit_mask, eval_mask, **_kwargs):
        return events.loc[fit_mask].copy(), events.loc[eval_mask].copy()

    def fake_evaluate(fit, evaluation):
        fit_max_years.append(int(fit["year"].max()))
        return [
            {
                "setup": setup,
                "matrix": "test",
                "feature_count": 1,
                "fit_rows": len(fit),
                "evaluation_rows": len(evaluation),
                "auc": 0.51,
                "top_decile_precision": 0.55,
                "top_decile_excess": 0.02,
                "mean_excess_all": 0.0,
            }
            for setup in ("a", "b")
        ]

    monkeypatch.setattr(comparison, "prepare_pair", fake_prepare)
    monkeypatch.setattr(comparison, "evaluate_models", fake_evaluate)
    monkeypatch.setattr(comparison, "active_model_names", lambda: ["a", "b"])

    outer, skipped = comparison.run_outer_years(
        events,
        inner,
        start_test_year=2020,
        end_test_year=2021,
        min_inner_folds=2,
        top_tickers=100,
        top_names=50,
    )

    assert skipped == []
    assert fit_max_years == [2019, 2020]
    assert set(outer.groupby("test_year")["setup"].count()) == {2}
    assert (outer["outer_train_year_max"] == outer["test_year"] - 1).all()


def test_summary_keeps_partial_2026_out_of_full_year_average(monkeypatch):
    monkeypatch.setattr(comparison, "active_model_names", lambda: ["a"])
    outer = pd.DataFrame(
        [
            {
                "test_year": year,
                "setup": "a",
                "auc": 0.51,
                "top_decile_precision": 0.55,
                "top_decile_excess": 0.02 if year <= 2025 else -0.20,
            }
            for year in range(2020, 2027)
        ]
    )

    summary = comparison.summarize(outer)
    full = summary.loc[summary["period"].eq("full_years_2020_2025")].iloc[0]
    partial = summary.loc[
        summary["period"].eq("including_partial_2026")
    ].iloc[0]

    assert full["years"] == 6
    assert full["mean_top_decile_excess"] == 0.02
    assert partial["mean_top_decile_excess"] < 0.02
