"""Focused tests for the bucketed-target diagnostic helpers."""

import numpy as np
import pandas as pd
import pytest

from bucketed_target_experiment import (
    _bucketize,
    _expected_excess,
    _top_n_excess,
    render_html,
)


def test_bucketize_uses_fixed_edges():
    values = pd.Series([-0.20, -0.10, -0.01, 0.00, 0.09, 0.10, 0.20])
    result = _bucketize(values, [-0.10, 0.0, 0.10])

    assert result.tolist() == [0, 1, 1, 2, 2, 3, 3]


def test_expected_excess_uses_training_bucket_means():
    probabilities = np.array([[0.25, 0.75], [0.80, 0.20]])
    result = _expected_excess(
        probabilities,
        classes=np.array([0, 1]),
        train_means={0: -0.10, 1: 0.20},
    )

    assert result == pytest.approx([0.125, -0.04])


def test_top_n_excess_uses_highest_scores():
    frame = pd.DataFrame({"excess_return_20d": [0.01, 0.20, -0.10]})

    assert _top_n_excess(frame, np.array([0.2, 0.9, 0.1]), 2) == pytest.approx(
        0.105
    )


def test_report_labels_binary_as_same_clean_data_control():
    top_rows = pd.DataFrame(
        {
            "test_year": [2020],
            "model": ["gaussian_nb_log1p"],
            "binary_top_decile_excess": [0.01],
            "bucketed_top_decile_excess": [0.00],
            "binary_top5_excess": [0.02],
            "bucketed_top5_excess": [-0.01],
            "binary_top10_excess": [0.01],
            "bucketed_top10_excess": [0.00],
        }
    )
    portfolio = pd.DataFrame(
        {
            "period": ["full_years_2022_2025"],
            "model": ["gaussian_nb_log1p"],
            "score_type": ["binary"],
            "mean_portfolio_return": [0.10],
            "mean_excess_vs_monthly_spy": [0.02],
            "positive_excess_years": [3],
        }
    )

    report = render_html(
        top_rows,
        portfolio,
        historical_table="hist",
        live_table="live",
        edges=[-0.1, 0.0, 0.1],
    )

    assert "not an old or corrupted dataset" in report
    assert "reject the bucketed target" in report
