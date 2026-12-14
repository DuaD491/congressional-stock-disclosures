import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from ml_core.metrics import (
    auc_score,
    evaluate,
    mean_return_top_quantile,
    precision_at_quantile,
    top_quantile_tail_metrics,
)


def test_auc_score_matches_sklearn():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, size=200)
    s = rng.random(200)
    assert auc_score(y, s) == pytest.approx(roc_auc_score(y, s))


def test_auc_score_degenerate_classes():
    assert auc_score(np.ones(10), np.random.rand(10)) is None
    assert auc_score(np.zeros(10), np.random.rand(10)) is None


def test_precision_at_quantile_top_decile():
    # Scores 0..99; top decile is scores >= 90.1 -> rows 91..99 plus 90 boundary.
    y = np.zeros(100, dtype=int)
    y[95:] = 1  # 5 positives, all inside the top decile
    scores = np.arange(100, dtype=float)
    precision = precision_at_quantile(y, scores, quantile=0.9)
    cutoff = np.quantile(scores, 0.9)
    expected = y[scores >= cutoff].mean()
    assert precision == pytest.approx(expected)


def test_mean_return_top_quantile():
    scores = np.arange(10, dtype=float)
    returns = np.linspace(-0.05, 0.04, 10)
    cutoff = np.quantile(scores, 0.9)
    expected = returns[scores >= cutoff].mean()
    assert mean_return_top_quantile(returns, scores, quantile=0.9) == pytest.approx(expected)


def test_top_quantile_tail_metrics_counts_realized_tail_overlap():
    returns = np.arange(100, dtype=float)
    scores = np.zeros(100, dtype=float)
    scores[85:95] = 1.0

    metrics = top_quantile_tail_metrics(returns, scores)

    assert metrics["selected_count"] == 10
    assert metrics["actual_tail_count"] == 10
    assert metrics["overlap_count"] == 5
    assert metrics["tail_recall"] == pytest.approx(0.5)
    assert metrics["tail_precision"] == pytest.approx(0.5)
    assert metrics["selected_share"] == pytest.approx(0.1)
    assert metrics["capture_lift"] == pytest.approx(5.0)


@pytest.mark.parametrize(
    ("returns", "scores", "quantile", "message"),
    [
        ([], [], 0.9, "must not be empty"),
        ([1.0], [1.0, 2.0], 0.9, "equal length"),
        ([1.0], [1.0], 1.0, "strictly between"),
        ([np.nan], [1.0], 0.9, "finite"),
    ],
)
def test_top_quantile_tail_metrics_rejects_invalid_inputs(
    returns, scores, quantile, message
):
    with pytest.raises(ValueError, match=message):
        top_quantile_tail_metrics(returns, scores, quantile=quantile)


def test_evaluate_threshold_depends_on_score_range():
    frame = pd.DataFrame(
        {
            "y": [0, 0, 1, 1],
            "r": [-0.01, -0.02, 0.03, 0.04],
        }
    )
    # Probability-like scores: threshold 0.5.
    proba = np.array([0.1, 0.4, 0.6, 0.9])
    metrics = evaluate(frame, proba, target_col="y", return_col="r")
    assert metrics["accuracy"] == 1.0
    # Decision-function scores: threshold 0.
    margins = np.array([-2.0, -0.5, 0.5, 2.0])
    metrics = evaluate(frame, margins, target_col="y", return_col="r")
    assert metrics["accuracy"] == 1.0
    assert metrics["auc"] == 1.0
    assert metrics["rows"] == 4
