"""Focused tests for false-negative capture summaries and score selection."""

import numpy as np
import pandas as pd

import missed_winners_analysis as analysis


def test_score_all_test_years_uses_validation_threshold(monkeypatch):
    train = pd.DataFrame({"split": ["train"]})
    validation = pd.DataFrame({"split": ["validation"]})
    test = pd.DataFrame(
        {
            "excess_return_20d": [0.03, -0.01, 0.10],
            "forward_return_20d": [0.04, -0.02, 0.12],
        }
    )

    monkeypatch.setattr(
        analysis,
        "split_year_with_buckets",
        lambda *_args, **_kwargs: (train, validation, test),
    )
    monkeypatch.setattr(
        analysis,
        "_fit_three_way",
        lambda *_args, **_kwargs: (
            np.array([0.0, 0.25, 0.5, 0.75, 1.0]),
            np.array([0.89, 0.91, 0.20]),
            {},
            {},
            1,
        ),
    )

    scored = analysis.score_all_test_years(
        pd.DataFrame(),
        start_test_year=2022,
        end_test_year=2022,
        top_tickers=100,
        top_names=50,
    )

    # Validation q90 is 0.9, so test scores are selected against that fixed
    # threshold rather than against a percentile calculated from the test set.
    assert scored["selected"].tolist() == [False, True, False]
    assert scored["winner"].tolist() == [True, False, True]
    assert scored["test_year"].tolist() == [2022, 2022, 2022]


def test_capture_by_magnitude_reports_base_rate_and_winner_buckets():
    scored = pd.DataFrame(
        {
            "winner": [True, True, True, False],
            "excess": [0.01, 0.07, 0.25, -0.02],
            "selected": [False, True, True, False],
            "score_percentile": [0.2, 0.8, 1.0, 0.1],
        }
    )

    result = analysis.capture_by_magnitude(scored).set_index("excess_bucket")

    assert result.loc["0-2%", "capture_rate"] == 0.0
    assert result.loc["5-10%", "capture_rate"] == 1.0
    assert result.loc["20-inf%", "capture_rate"] == 1.0
    assert (result["base_selection_rate"] == 0.5).all()


def test_yearly_recall_uses_winners_and_big_winners_only():
    scored = pd.DataFrame(
        {
            "test_year": [2022, 2022, 2022, 2023],
            "winner": [True, True, False, True],
            "excess": [0.02, 0.15, -0.01, 0.20],
            "selected": [False, True, True, False],
        }
    )

    result = analysis.yearly_recall(scored).set_index("test_year")

    assert result.loc[2022, "winners"] == 2
    assert result.loc[2022, "winners_captured"] == 1
    assert result.loc[2022, "winner_recall"] == 0.5
    assert result.loc[2022, "big_winners_10pct_plus"] == 1
    assert result.loc[2022, "big_capture_rate"] == 1.0
    assert result.loc[2023, "big_capture_rate"] == 0.0
