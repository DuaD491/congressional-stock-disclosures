import numpy as np
import pandas as pd
import pytest

from compare_gnb_score_deciles import (
    assign_equal_count_deciles,
    profile_statistics,
    render_html,
    summarize_deciles,
)


def test_assign_equal_count_deciles_is_balanced_and_ordered():
    scores = np.array([0.8, 0.1, 0.4, 0.7, 0.2, 0.3, 1.0, 0.6, 0.9, 0.5, 0.0])

    deciles = assign_equal_count_deciles(scores)

    counts = pd.Series(deciles).value_counts().sort_index()
    assert counts.index.tolist() == list(range(1, 11))
    assert counts.max() - counts.min() <= 1
    ordered = pd.DataFrame({"score": scores, "decile": deciles}).sort_values(
        "score"
    )
    assert ordered["decile"].is_monotonic_increasing


def test_assign_equal_count_deciles_handles_ties_deterministically():
    scores = np.ones(20)

    first = assign_equal_count_deciles(scores)
    second = assign_equal_count_deciles(scores)

    np.testing.assert_array_equal(first, second)
    np.testing.assert_array_equal(first, np.repeat(np.arange(1, 11), 2))


@pytest.mark.parametrize(
    "scores",
    [np.arange(9, dtype=float), np.array([0.0] * 9 + [np.nan])],
)
def test_assign_equal_count_deciles_rejects_invalid_scores(scores):
    with pytest.raises(ValueError):
        assign_equal_count_deciles(scores)


def _yearly_rows() -> pd.DataFrame:
    rows = []
    for year, events, shift in ((2020, 2, 0.0), (2021, 8, 0.10)):
        for decile in range(1, 11):
            mean_excess = shift + decile / 100.0
            rows.append(
                {
                    "test_year": year,
                    "score_decile": decile,
                    "events": events,
                    "event_share": 0.10,
                    "score_median": decile / 10.0,
                    "mean_stock_return": mean_excess + 0.01,
                    "mean_spy_return": 0.01,
                    "mean_spy_excess": mean_excess,
                    "beat_spy_rate": 0.40 + decile / 100.0,
                    "sum_spy_excess": mean_excess * events,
                    "beat_spy_events": int(round((0.40 + decile / 100.0) * events)),
                }
            )
    return pd.DataFrame(rows)


def test_summarize_deciles_uses_equal_year_and_pooled_calculations():
    summary = summarize_deciles(_yearly_rows()).set_index("score_decile")

    first = summary.loc[1]
    assert first["equal_year_mean_spy_excess"] == pytest.approx(0.06)
    assert first["pooled_mean_spy_excess"] == pytest.approx(0.09)
    assert first["total_events"] == 10


def test_profile_and_html_explain_the_score_order():
    yearly = _yearly_rows()
    summary = summarize_deciles(yearly)
    profile = profile_statistics(summary)

    assert profile.loc[0, "adjacent_decile_increases"] == 9
    assert profile.loc[0, "top_minus_bottom_spy_excess"] == pytest.approx(0.09)
    report = render_html(yearly, summary, profile)
    assert "Group 1 contains the lowest scores" in report
    assert "research groups rather than thresholds" in report
    assert "highest score group exceeds the lowest score group" in report
