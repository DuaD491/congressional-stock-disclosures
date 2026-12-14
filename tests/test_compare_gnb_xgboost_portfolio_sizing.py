import numpy as np
import pandas as pd

from compare_gnb_xgboost_portfolio_sizing import (
    build_sizing_intents,
    select_by_validation_thresholds,
    sizing_deltas,
    summarize_portfolios,
)


def test_validation_thresholds_do_not_use_test_distribution():
    test = pd.DataFrame(
        {
            "label_excess_20d": [0, 1, 1],
            "excess_return_20d": [-0.01, 0.02, 0.03],
        }
    )
    selected, metrics = select_by_validation_thresholds(
        test,
        np.arange(10, dtype=float),
        np.array([7.9, 8.2, 9.5]),
        test_year=2024,
        model="xgboost",
    )
    assert metrics["val_q90"] == 8.1
    assert np.isclose(metrics["val_q95"], 8.55)
    assert selected["band"].tolist() == ["q90_95", "q95_plus"]


def test_build_sizing_intents_changes_only_notionals():
    selected = pd.DataFrame(
        {
            "model": ["xgboost", "xgboost"],
            "entry_date": pd.to_datetime(["2024-01-03", "2024-01-04"]),
            "score": [0.91, 0.96],
            "band": ["q90_95", "q95_plus"],
            "test_year": [2024, 2024],
            "row_source": ["historical", "historical"],
            "ticker_normalized": ["AAA", "BBB"],
        }
    )
    intents = build_sizing_intents(selected)
    standard = intents[intents["sizing"].eq("standard_250_500")]
    doubled = intents[intents["sizing"].eq("doubled_500_1000")]
    assert standard["notional"].tolist() == [250.0, 500.0]
    assert doubled["notional"].tolist() == [500.0, 1000.0]
    assert standard["intent_id"].tolist() == doubled["intent_id"].tolist()


def test_summary_and_deltas_exclude_partial_year():
    rows = []
    for year in (2024, 2026):
        for sizing, multiplier in (
            ("standard_250_500", 1),
            ("doubled_500_1000", 2),
        ):
            rows.append(
                {
                    "test_year": year,
                    "model": "xgboost",
                    "sizing": sizing,
                    "signals": 10,
                    "fills": 8 if multiplier == 1 else 6,
                    "cash_drops": 2 if multiplier == 1 else 4,
                    "captured_signal_share": 0.8 if multiplier == 1 else 0.6,
                    "profit_eur": 100 * multiplier,
                    "portfolio_return": 0.01 * multiplier,
                    "spy_monthly_dca_return": 0.005,
                    "excess_vs_monthly_spy": 0.005
                    if multiplier == 1
                    else 0.015,
                    "sharpe": 1.0,
                    "max_drawdown": -0.1 * multiplier,
                    "avg_open_positions": 4 / multiplier,
                }
            )
    summary = summarize_portfolios(
        pd.DataFrame(rows), complete_through_year=2025
    )
    assert set(summary["years"]) == {1}
    delta = sizing_deltas(summary).iloc[0]
    assert delta["delta_mean_profit_eur"] == 100
    assert np.isclose(delta["delta_captured_signal_share"], -0.2)
