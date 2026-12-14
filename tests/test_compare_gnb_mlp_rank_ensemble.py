import numpy as np
import pandas as pd
import pytest

from compare_gnb_mlp_rank_ensemble import (
    ENSEMBLE_SETUP,
    GNB_SETUP,
    MLP_SETUP,
    _setup_scores,
    summarize_fixed,
)


def test_rank_ensemble_averages_training_reference_percentiles():
    components = {
        GNB_SETUP: {
            "train_rank_scores": np.array([0.0, 1.0, 2.0, 3.0]),
            "validation_rank_scores": np.array([0.5, 2.5]),
            "test_rank_scores": np.array([1.5, 4.0]),
            "validation_scores": np.array([0.1, 0.9]),
            "test_scores": np.array([0.2, 0.8]),
            "feature_count": 40,
        },
        MLP_SETUP: {
            "train_rank_scores": np.array([10.0, 20.0, 30.0, 40.0]),
            "validation_rank_scores": np.array([15.0, 35.0]),
            "test_rank_scores": np.array([25.0, 50.0]),
            "validation_scores": np.array([0.3, 0.7]),
            "test_scores": np.array([0.4, 0.6]),
            "feature_count": 30,
        },
    }

    val_scores, test_scores, feature_count = _setup_scores(
        components, ENSEMBLE_SETUP
    )

    assert val_scores == pytest.approx([0.25, 0.75])
    assert test_scores == pytest.approx([0.5, 1.0])
    assert feature_count == (
        '{"gnb_log1p_dup_3_2_2": 40, "mlp_focused_5x_2x_2x": 30}'
    )


def test_component_setup_keeps_original_scores():
    components = {
        GNB_SETUP: {
            "validation_scores": np.array([0.2, 0.8]),
            "test_scores": np.array([0.3, 0.7]),
            "feature_count": 40,
        }
    }
    val_scores, test_scores, count = _setup_scores(components, GNB_SETUP)
    assert val_scores == pytest.approx([0.2, 0.8])
    assert test_scores == pytest.approx([0.3, 0.7])
    assert count == 40


def test_summary_keeps_three_setups_separate():
    rows = []
    for setup, auc, excess in (
        (GNB_SETUP, 0.51, 0.03),
        (MLP_SETUP, 0.52, 0.02),
        (ENSEMBLE_SETUP, 0.53, 0.04),
    ):
        rows.append(
            {
                "test_year": 2022,
                "setup": setup,
                "test_auc": auc,
                "test_top_decile_precision": 0.60,
                "test_top_decile_excess": excess,
                "portfolio_total_return": 0.10,
                "portfolio_excess_vs_monthly_spy": 0.05,
                "orders_filled": 10,
            }
        )
    summary = summarize_fixed(pd.DataFrame(rows)).set_index("setup")
    assert set(summary.index) == {GNB_SETUP, MLP_SETUP, ENSEMBLE_SETUP}
    assert summary.loc[ENSEMBLE_SETUP, "mean_top_decile_excess"] == pytest.approx(0.04)
