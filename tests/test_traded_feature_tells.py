"""Tests for the winner-vs-loser feature-tell statistics."""
import numpy as np
import pandas as pd
import pytest

from traded_feature_tells import compare_categorical, compare_numeric, holm_adjust


def _frame(n=400, seed=0):
    rng = np.random.default_rng(seed)
    winner = np.array([True] * (n // 2) + [False] * (n // 2))
    df = pd.DataFrame(
        {
            "perfect": winner.astype(float) + rng.normal(0, 0.01, n),  # near-perfect tell
            "noise": rng.normal(0, 1, n),                              # no tell
            "grp": np.where(rng.uniform(size=n) < 0.5, "A", "B"),
        }
    )
    # Make category A strongly winner-heavy.
    df.loc[winner & (df.grp == "B"), "grp"] = "A"
    return df, pd.Series(winner)


def test_numeric_separation_and_ordering():
    df, winner = _frame()
    num = compare_numeric(df, ["perfect", "noise"], winner)
    assert list(num["feature"])[0] == "perfect"          # sorted by separation
    top = num.iloc[0]
    assert top["auc_winner_higher"] > 0.95
    assert top["p_unadjusted"] < 1e-10
    noise = num[num.feature == "noise"].iloc[0]
    assert abs(noise["auc_winner_higher"] - 0.5) < 0.1


def test_categorical_win_rates_and_chi2():
    df, winner = _frame()
    feat, levels = compare_categorical(df, ["grp"], winner)
    assert feat.iloc[0]["p_unadjusted"] < 1e-10
    lv = levels.set_index("level")
    assert lv.loc["A", "win_rate"] > lv.loc["B", "win_rate"]


def test_holm_adjustment_monotone_and_bounded():
    p = pd.Series([0.001, 0.04, 0.5])
    adj = holm_adjust(p)
    assert adj.iloc[0] == pytest.approx(0.003)   # 3 * 0.001
    assert adj.iloc[1] == pytest.approx(0.08)    # 2 * 0.04
    assert adj.iloc[2] == pytest.approx(0.5)     # 1 * 0.5, capped by monotonicity rules
    assert (adj <= 1.0).all() and (adj >= p).all()
