import numpy as np
import pandas as pd

from compare_all_models_threshold_portfolios import (
    add_zero_signal_portfolio_rows,
    build_all_model_intents,
    paired_threshold_differences,
)


def _selected() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "entry_date": pd.to_datetime(["2024-01-03", "2024-01-04"]),
            "score": [0.91, 0.96],
            "band": ["q90_95", "q95_plus"],
            "test_year": [2024, 2024],
            "row_source": ["historical", "historical"],
            "ticker_normalized": ["AAA", "BBB"],
        }
    )


def test_all_model_intents_preserve_model_and_threshold_identity():
    selected = {
        ("gaussian_nb_log1p", "previous_year"): _selected(),
        ("logistic_l2", "all_training_rows"): _selected(),
    }
    intents = build_all_model_intents(
        selected,
        p90_notional=500.0,
        p95_notional=1000.0,
    )
    assert intents["notional"].tolist() == [500.0, 1000.0, 500.0, 1000.0]
    assert set(intents["model"]) == {"gaussian_nb_log1p", "logistic_l2"}
    assert set(intents["sizing"]) == {
        "previous_year",
        "all_training_rows",
    }


def test_paired_difference_uses_same_model_year_pairs():
    rows = []
    for model, offset in (("a", 0.0), ("b", 0.1)):
        for year, previous, training in (
            (2020, 0.01, 0.03),
            (2021, 0.02, 0.01),
            (2026, 9.0, -9.0),
        ):
            for method, excess in (
                ("previous_year", previous + offset),
                ("all_training_rows", training + offset),
            ):
                rows.append(
                    {
                        "test_year": year,
                        "model": model,
                        "threshold_method": method,
                        "excess_vs_monthly_spy": excess,
                    }
                )
    result = paired_threshold_differences(
        pd.DataFrame(rows), complete_through_year=2025
    )
    assert set(result["model"]) == {"a", "b"}
    assert set(result["paired_years"]) == {2}
    assert np.allclose(result["mean_difference"], 0.005)
    assert set(result["all_training_wins"]) == {1}
    assert set(result["previous_year_wins"]) == {1}


def test_zero_signal_arm_is_kept_as_zero_return_portfolio():
    simulated = pd.DataFrame(
        [
            {
                "test_year": 2024,
                "model": "gaussian_nb",
                "sizing": "previous_year",
                "signals": 2,
                "fills": 2,
                "cash_drops": 0,
                "captured_signal_share": 1.0,
                "profit_eur": 120.0,
                "portfolio_return": 0.01,
                "spy_monthly_dca_return": 0.08,
                "excess_vs_monthly_spy": -0.07,
                "sharpe": 0.5,
                "max_drawdown": -0.02,
                "avg_open_positions": 0.4,
            }
        ]
    )
    selected = {
        ("gaussian_nb", "previous_year"): _selected(),
        ("extra_trees", "all_training_rows"): _selected().iloc[0:0],
    }
    result = add_zero_signal_portfolio_rows(
        simulated,
        selected,
        test_year=2024,
        spy_return=0.08,
    )
    empty = result[
        result["model"].eq("extra_trees")
        & result["sizing"].eq("all_training_rows")
    ].iloc[0]
    assert empty["signals"] == 0
    assert empty["portfolio_return"] == 0.0
    assert empty["excess_vs_monthly_spy"] == -0.08
    assert np.isnan(empty["captured_signal_share"])
