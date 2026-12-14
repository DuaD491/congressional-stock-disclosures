"""Tests for the spike/dynamics math of the traded-score analysis."""
import numpy as np
import pandas as pd
import pytest

from traded_score_spike_analysis import spike_metrics, summarize_spikes


def _prices_from_daily(daily):
    """Closes p0..p20 from 20 daily simple returns."""
    return 100.0 * np.cumprod([1.0, *[1.0 + r for r in daily]])


def test_gradual_winner_low_spike_share():
    m = spike_metrics(_prices_from_daily([0.005] * 20))  # +0.5% every day
    assert m["winner"]
    assert m["spike_share"] == pytest.approx(1 / 20)     # uniform -> 5%
    assert m["pos_day_share"] == pytest.approx(1.0)


def test_one_day_spike_winner():
    daily = [0.0] * 20
    daily[7] = 0.10                                      # single +10% day
    m = spike_metrics(_prices_from_daily(daily))
    assert m["winner"]
    assert m["spike_share"] == pytest.approx(1.0)


def test_loser_with_early_winning_spike():
    daily = [-0.01] * 20
    daily[2] = 0.05                                      # +5% pop on day 3, then bleeds
    m = spike_metrics(_prices_from_daily(daily))
    assert not m["winner"]
    assert m["peak_cum"] >= 0.02                         # was meaningfully up
    assert m["peak_session"] == 3
    assert 0 < m["spike_share"] < 1                      # worst day is a fraction of the loss


def test_short_series_rejected():
    assert spike_metrics(np.linspace(100, 110, 10)) is None


def test_summarize_groups_winners_and_losers():
    rows = []
    for daily in ([0.005] * 20, [0.01] * 20):            # two gradual winners
        rows.append(spike_metrics(_prices_from_daily(daily)))
    lose = [-0.005] * 20
    rows.append(spike_metrics(_prices_from_daily(lose)))  # one gradual loser
    df = pd.DataFrame(rows)
    s = summarize_spikes(df).set_index("group")
    assert int(s.loc["winners", "n"]) == 2
    assert int(s.loc["losers", "n"]) == 1
    assert s.loc["winners", "median_spike_share"] == pytest.approx(0.05, abs=1e-9)
