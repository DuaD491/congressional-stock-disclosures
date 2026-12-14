from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml_core.portfolio import simulate_orders_with_capacity
from portfolio_cost_capacity_sweep import (
    COST_GRID,
    SLIPPAGE_STRESS_COSTS,
    build_parser,
    selected_cost_grid,
)


def test_default_cost_grid_remains_the_archived_four_cells():
    assert selected_cost_grid() == COST_GRID
    assert selected_cost_grid() == (
        ("0bps+0eur", 0.0, 0.0),
        ("5bps+0eur", 5.0, 0.0),
        ("0bps+1eur", 0.0, 1.0),
        ("5bps+1eur", 5.0, 1.0),
    )


def test_slippage_stress_appends_each_requested_cell_once():
    extended = selected_cost_grid(include_slippage_stress=True)

    assert extended == COST_GRID + SLIPPAGE_STRESS_COSTS
    assert len(extended) == 6
    assert len({label for label, _bps, _fee in extended}) == len(extended)
    assert extended.count(("15bps+1eur", 15.0, 1.0)) == 1
    assert extended.count(("25bps+1eur", 25.0, 1.0)) == 1


def test_parser_enables_slippage_stress_only_when_requested():
    basic = build_parser().parse_args(["--output-dir", "basic"])
    stressed = build_parser().parse_args(
        ["--include-slippage-stress", "--output-dir", "stress"]
    )

    assert basic.output_dir == Path("basic")
    assert basic.include_slippage_stress is False
    assert stressed.include_slippage_stress is True


def test_higher_basis_point_costs_reduce_ample_cash_equity_per_side():
    calendar = pd.DatetimeIndex(pd.bdate_range("2022-01-03", periods=25))
    key = ("historical", "AAA")
    prices = {key: pd.Series(100.0, index=calendar)}
    notional = 1000.0
    capital = 5000.0
    intents = pd.DataFrame(
        [
            {
                "entry_date": calendar[0] - pd.Timedelta(days=1),
                "score": 0.9,
                "notional": notional,
                "price_key": key,
            }
        ]
    )

    ending_equity = []
    for cost_bps in (5.0, 15.0, 25.0):
        equity, stats, _fills = simulate_orders_with_capacity(
            intents,
            prices,
            calendar,
            capital=capital,
            hold_days=20,
            cost_bps=cost_bps,
            flat_fee=1.0,
            capacity_mode="baseline",
        )
        expected_cost = 2.0 * (notional * cost_bps / 10_000.0 + 1.0)
        assert stats["filled"] == 1
        assert equity["equity"].iloc[-1] == pytest.approx(
            capital - expected_cost
        )
        ending_equity.append(float(equity["equity"].iloc[-1]))

    assert np.all(np.diff(ending_equity) < 0)
