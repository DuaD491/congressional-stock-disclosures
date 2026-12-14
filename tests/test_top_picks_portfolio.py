"""DB-free test for the top-N-picks equal-weight portfolio helper."""
import numpy as np
import pandas as pd
import pytest

from all_models_top_picks_portfolio import top_pick_portfolio


def _frame():
    # 6 events; scores pick the top rows. forward/excess/benchmark/label per row.
    return pd.DataFrame({
        "ticker_normalized": ["A", "B", "C", "D", "E", "F"],
        "forward_return_20d": [0.10, 0.05, -0.02, 0.20, 0.00, -0.30],
        "excess_return_20d": [0.08, 0.03, -0.04, 0.18, -0.01, -0.32],
        "benchmark_return_20d": [0.02, 0.02, 0.02, 0.02, 0.01, 0.02],
        "label_excess_20d": [1, 1, 0, 1, 0, 0],
    })


def test_top_picks_selects_highest_scores_equal_weight():
    frame = _frame()
    scores = np.array([0.9, 0.1, 0.2, 0.8, 0.3, 0.05])  # top-3 by score: A(.9), D(.8), E(.3)
    port = top_pick_portfolio(frame, scores, top_picks=3)
    assert port["n_picks"] == 3
    assert port["tickers"] == "A;D;E"
    # equal-weight means over A, D, E
    assert port["portfolio_return"] == pytest.approx((0.10 + 0.20 + 0.00) / 3)
    assert port["portfolio_excess"] == pytest.approx((0.08 + 0.18 - 0.01) / 3)
    assert port["hit_rate"] == pytest.approx((1 + 1 + 0) / 3)


def test_top_picks_caps_at_available_rows():
    frame = _frame().head(2)
    port = top_pick_portfolio(frame, np.array([0.4, 0.6]), top_picks=5)
    assert port["n_picks"] == 2  # only 2 rows available; "only top 5, not more" but never invents rows
