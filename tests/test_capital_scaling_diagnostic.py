"""DB-free tests for the pre-registered capital-scaling accounting."""

import numpy as np
import pandas as pd
import pytest

from capital_scaling_diagnostic import (
    build_html,
    captured_signal_share,
    simulate_capital_grid_for_year,
    summarize,
)
from portfolio_cost_capacity_sweep import build_intents


def test_custom_ticket_sizes_are_applied_to_both_score_bands():
    selected = pd.DataFrame(
        {
            "entry_date": pd.to_datetime(["2024-01-02", "2024-01-03"]),
            "score": [0.91, 0.96],
            "band": ["q90_95", "q95_plus"],
            "test_year": [2024, 2024],
            "row_source": ["historical", "historical"],
            "ticker_normalized": ["AAA", "BBB"],
        }
    )

    intents = build_intents(
        selected,
        p90_notional=500.0,
        p95_notional=1000.0,
    )

    assert intents["notional"].tolist() == [500.0, 1000.0]


def _synthetic_inputs():
    calendar = pd.DatetimeIndex(pd.bdate_range("2022-01-03", periods=45))
    keys = [("historical", ticker) for ticker in ("AAA", "BBB", "CCC")]
    price_lookup = {
        key: pd.Series(100.0 + np.arange(len(calendar)) * 0.1, index=calendar)
        for key in keys
    }
    entry = calendar[0] - pd.Timedelta(days=1)
    intents = pd.DataFrame(
        [
            {
                "entry_date": entry,
                "score": 0.9 - index * 0.01,
                "notional": 250.0,
                "price_key": key,
            }
            for index, key in enumerate(keys)
        ]
    )
    spy = pd.Series(400.0 + np.arange(len(calendar)) * 0.2, index=calendar)
    return intents, price_lookup, spy


def test_capital_grid_fills_are_monotone_and_unbounded_fills_all_priceable():
    intents, price_lookup, spy = _synthetic_inputs()
    cells = simulate_capital_grid_for_year(
        intents,
        price_lookup,
        spy,
        test_year=2022,
        capital_grid=(("one", 252.0), ("two", 504.0), ("unbounded", 1e9)),
        capacity_modes=("baseline",),
    ).sort_values("capital_order")

    assert cells["fills"].tolist() == sorted(cells["fills"].tolist())
    assert cells.iloc[-1]["fills"] == len(intents)
    assert cells.iloc[-1]["dropped_cash"] == 0
    assert cells.iloc[-1]["captured_signal_share"] == pytest.approx(1.0)


def test_captured_signal_share_matches_registered_formula():
    assert captured_signal_share(7, 3) == pytest.approx(0.7)
    assert np.isnan(captured_signal_share(0, 0))


def test_summary_uses_aggregate_capture_and_adjacent_marginal_profit():
    cells = pd.DataFrame(
        [
            {
                "test_year": year,
                "capacity_mode": "baseline",
                "capital_order": order,
                "capital_label": label,
                "capital_eur": capital,
                "fills": fills,
                "queue_fills": 0,
                "dropped_cash": drops,
                "ending_equity_eur": capital + profit,
                "absolute_profit_eur": profit,
                "total_return": profit / capital,
                "sharpe": 1.0,
                "max_drawdown": -0.1,
                "information_ratio": 0.2,
                "avg_open_positions": 2.0,
            }
            for year in (2022, 2023)
            for order, label, capital, fills, drops, profit in (
                (0, "EUR 6,000", 6000.0, 6, 4, 600.0),
                (1, "EUR 12,000", 12000.0, 9, 1, 900.0),
            )
        ]
    )

    result = summarize(cells).sort_values("capital_order")

    assert result.iloc[0]["captured_signal_share"] == pytest.approx(0.6)
    assert result.iloc[1]["captured_signal_share"] == pytest.approx(0.9)
    assert result.iloc[1]["delta_mean_profit_eur"] == pytest.approx(300.0)
    assert result.iloc[1]["marginal_alpha_per_eur"] == pytest.approx(300.0 / 6000.0)

    report = build_html(result, cells)
    assert "Interpretation trap" in report
    assert "Captured-signal share versus capital" in report
    assert "Marginal profit per additional EUR" in report
