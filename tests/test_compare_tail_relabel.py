"""Tests for fixed q80 target-comparison metrics and summaries."""

import numpy as np
import pandas as pd
import pytest

from compare_tail_relabel import evaluate_scores, summarize, summarize_sensitivity


def test_evaluate_scores_reports_tail_capture_and_enrichment():
    test = pd.DataFrame(
        {
            "label_excess_20d": [0, 0, 1, 1],
            "label_excess_tail": [0, 0, 1, 1],
            "excess_return_20d": [-0.02, -0.01, 0.08, 0.20],
        }
    )
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    validation_scores = np.array([0.05, 0.10, 0.85, 0.95])

    metrics = evaluate_scores(test, scores, validation_scores=validation_scores)

    assert metrics["auc_tail"] == pytest.approx(1.0)
    assert metrics["auc_beat_spy"] == pytest.approx(1.0)
    assert metrics["rank_selected_rows"] == 1
    assert metrics["rank_selection_rate"] == pytest.approx(0.25)
    assert metrics["rank_tail_precision"] == pytest.approx(1.0)
    assert metrics["rank_tail_capture"] == pytest.approx(0.5)
    assert metrics["rank_tail_capture_enrichment"] == pytest.approx(2.0)
    assert metrics["rank_mean_excess"] == pytest.approx(0.20)


def test_summary_reports_tail_model_deltas_against_control():
    yearly = pd.DataFrame(
        [
            {
                "test_year": year,
                "setup": setup,
                "auc_beat_spy": 0.51 + gain,
                "auc_tail": 0.52 + gain,
                "rank_tail_precision": 0.30 + gain,
                "rank_tail_capture": 0.15 + gain,
                "rank_tail_capture_enrichment": 1.5 + gain,
                "rank_mean_excess": 0.03 + gain,
                "deploy_selection_rate": 0.10,
                "deploy_tail_precision": 0.30 + gain,
                "deploy_tail_capture": 0.15 + gain,
                "deploy_tail_capture_enrichment": 1.5 + gain,
                "deploy_mean_excess": 0.025 + gain,
            }
            for year in (2022, 2023)
            for setup, gain in (("beat_spy", 0.0), ("tail_q80", 0.02))
        ]
    )

    result = summarize(yearly).set_index("setup")

    assert result.loc["beat_spy", "delta_mean_auc_tail_vs_beat_spy"] == pytest.approx(0.0)
    assert result.loc["tail_q80", "delta_mean_auc_tail_vs_beat_spy"] == pytest.approx(0.02)
    assert result.loc["tail_q80", "delta_mean_rank_tail_capture_vs_beat_spy"] == pytest.approx(0.02)
    assert result.loc["tail_q80", "delta_mean_rank_excess_vs_beat_spy"] == pytest.approx(0.02)
    assert result.loc["tail_q80", "positive_rank_excess_years"] == 2


def test_sensitivity_summary_excludes_requested_years():
    yearly = pd.DataFrame(
        [
            {
                "test_year": year,
                "setup": setup,
                "auc_tail": 0.5,
                "rank_tail_precision": 0.3,
                "rank_tail_capture": 0.2,
                "rank_mean_excess": excess,
                "deploy_tail_capture": 0.2,
                "deploy_mean_excess": excess,
            }
            for year, excess in ((2024, 0.01), (2025, 0.50), (2026, -0.20))
            for setup in ("beat_spy", "tail_q80")
        ]
    )

    result = summarize_sensitivity(yearly)
    ex_both = result[result["sample"] == "excluding 2025 and 2026"]

    assert set(ex_both["setup"]) == {"beat_spy", "tail_q80"}
    assert ex_both["years"].tolist() == [1, 1]
    assert ex_both["mean_rank_excess"].tolist() == pytest.approx([0.01, 0.01])
