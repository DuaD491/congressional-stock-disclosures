import pandas as pd
import pytest

from earnings_dup2_portfolio_comparison import (
    apply_notional_multiplier,
    fit_and_threshold_frames,
    summarize,
)


def test_notional_multiplier_scales_tickets_without_mutating_input():
    intents = pd.DataFrame({"notional": [250.0, 500.0], "score": [0.9, 0.95]})

    doubled = apply_notional_multiplier(intents, 2.0)

    assert intents["notional"].tolist() == [250.0, 500.0]
    assert doubled["notional"].tolist() == [500.0, 1000.0]
    assert doubled["notional_multiplier"].tolist() == [2.0, 2.0]


def test_notional_multiplier_rejects_nonpositive_values():
    with pytest.raises(ValueError, match="positive"):
        apply_notional_multiplier(pd.DataFrame({"notional": [250.0]}), 0.0)


def test_expanding_refit_includes_prior_validation_year_in_fit():
    train = pd.DataFrame({"row": [2017, 2018]})
    prior_year = pd.DataFrame({"row": [2019]})

    fit, reference = fit_and_threshold_frames(
        train,
        prior_year,
        training_protocol="expanding_refit",
    )

    assert fit["row"].tolist() == [2017, 2018, 2019]
    assert reference["row"].tolist() == [2019]


def test_original_protocol_keeps_prior_year_out_of_fit():
    train = pd.DataFrame({"row": [2017, 2018]})
    prior_year = pd.DataFrame({"row": [2019]})

    fit, reference = fit_and_threshold_frames(
        train,
        prior_year,
        training_protocol="y2_validation",
    )

    assert fit.equals(train)
    assert reference.equals(prior_year)


def test_summary_excludes_partial_2026_and_reports_control_deltas():
    cells = pd.DataFrame(
        [
            {
                "test_year": year,
                "setup": setup,
                "absolute_profit_eur": profit,
                "total_return": ret,
                "excess_vs_monthly_spy": ret - 0.02,
                "sharpe": sharpe,
                "max_drawdown": -0.10,
                "information_ratio": 0.5,
                "filled": 10,
                "dropped_cash": 2,
            }
            for year, values in (
                (2022, (("log1p_control", 100, 0.10, 1.0), ("log1p_earn_dup2", 120, 0.12, 1.2))),
                (2023, (("log1p_control", 200, 0.20, 2.0), ("log1p_earn_dup2", 240, 0.24, 2.4))),
                (2026, (("log1p_control", 999, 0.99, 9.9), ("log1p_earn_dup2", -999, -0.99, -9.9))),
            )
            for setup, profit, ret, sharpe in values
        ]
    )

    result = summarize(cells).set_index("setup")

    assert result.loc["log1p_control", "years"] == 2
    assert result.loc["log1p_control", "mean_sharpe"] == pytest.approx(1.5)
    assert result.loc["log1p_earn_dup2", "mean_sharpe"] == pytest.approx(1.8)
    assert result.loc["log1p_earn_dup2", "delta_mean_sharpe_vs_control"] == pytest.approx(0.3)
    assert result.loc["log1p_earn_dup2", "delta_mean_return_vs_control"] == pytest.approx(0.03)
