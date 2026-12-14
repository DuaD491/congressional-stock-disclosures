import numpy as np
import pandas as pd

from compare_portfolio_threshold_methods import (
    VALIDATION_PERCENTILE_GRID,
    build_method_intents,
    choose_validation_candidate,
    embargo_validation_portfolio_rows,
    equal_year_thresholds,
    percentile_thresholds,
    protocol_years,
    selected_rows,
)


def test_percentile_thresholds_match_numpy_quantiles():
    scores = np.arange(1.0, 11.0)
    q90, q95 = percentile_thresholds(
        scores,
        lower_quantile=0.90,
        upper_quantile=0.95,
    )
    assert np.isclose(q90, np.quantile(scores, 0.90))
    assert np.isclose(q95, np.quantile(scores, 0.95))


def test_three_year_thresholds_give_each_year_equal_weight():
    calibration = pd.DataFrame(
        {
            "year": [2021] * 2 + [2022] * 4 + [2023] * 8,
        }
    )
    scores = np.concatenate(
        [
            np.array([0.0, 1.0]),
            np.arange(4, dtype=float),
            np.arange(8, dtype=float),
        ]
    )
    q90, q95, details = equal_year_thresholds(
        calibration,
        scores,
        expected_years=(2021, 2022, 2023),
    )
    assert len(details) == 3
    assert np.isclose(q90, details["year_q90"].mean())
    assert np.isclose(q95, details["year_q95"].mean())
    pooled_q90 = np.quantile(scores, 0.90)
    assert not np.isclose(q90, pooled_q90)


def test_selected_rows_uses_frozen_thresholds_not_test_quantiles():
    frame = pd.DataFrame(
        {
            "label_excess_20d": [0, 1, 1, 0],
            "excess_return_20d": [-0.01, 0.02, 0.03, -0.02],
        }
    )
    selected = selected_rows(
        frame,
        np.array([0.20, 0.91, 0.96, 0.80]),
        q90=0.90,
        q95=0.95,
        method="fixed",
        evaluation_year=2024,
    )
    assert selected.index.tolist() == [1, 2]
    assert selected["band"].tolist() == ["q90_95", "q95_plus"]


def test_candidate_selection_reads_validation_fields_only():
    candidates = pd.DataFrame(
        {
            "candidate": ["a", "b"],
            "candidate_order": [0, 1],
            "validation_portfolio_excess": [0.01, 0.02],
            "validation_sharpe": [2.0, 1.0],
            "test_portfolio_excess": [999.0, -999.0],
        }
    )
    assert choose_validation_candidate(candidates) == "b"
    candidates["test_portfolio_excess"] *= -1000
    assert choose_validation_candidate(candidates) == "b"


def test_candidate_selection_ties_by_sharpe_then_registered_order():
    candidates = pd.DataFrame(
        {
            "candidate": ["a", "b", "c"],
            "candidate_order": [0, 1, 2],
            "validation_portfolio_excess": [0.02, 0.02, 0.02],
            "validation_sharpe": [1.0, 2.0, 2.0],
        }
    )
    assert choose_validation_candidate(candidates) == "b"


def test_method_intents_keep_requested_ticket_amounts():
    selected = pd.DataFrame(
        {
            "entry_date": pd.to_datetime(["2024-01-03", "2024-01-04"]),
            "score": [0.91, 0.96],
            "band": ["q90_95", "q95_plus"],
            "test_year": [2024, 2024],
            "row_source": ["historical", "historical"],
            "ticker_normalized": ["AAA", "BBB"],
        }
    )
    intents = build_method_intents(
        {"method": selected},
        p90_notional=500.0,
        p95_notional=1000.0,
    )
    assert intents["notional"].tolist() == [500.0, 1000.0]
    assert intents["sizing"].tolist() == ["method", "method"]


def test_validation_grid_is_fixed_and_contains_current_rule():
    assert len(VALIDATION_PERCENTILE_GRID) == 5
    assert ("q90_q95", 0.90, 0.95) in VALIDATION_PERCENTILE_GRID


def test_validation_portfolio_embargo_removes_test_boundary_holds():
    selected = pd.DataFrame(
        {
            "entry_date": pd.to_datetime(
                ["2024-11-15", "2024-11-18", "2024-12-20"]
            )
        }
    )
    result = embargo_validation_portfolio_rows(
        selected,
        outer_test_year=2025,
        embargo_days=45,
    )
    assert result["entry_date"].tolist() == [pd.Timestamp("2024-11-15")]


def test_protocol_years_keep_test_out_of_all_calibration_sources():
    boundaries = protocol_years(2025)
    assert boundaries == {
        "test_year": 2025,
        "base_train_through": 2023,
        "previous_validation_year": 2024,
        "multiyear_train_through": 2021,
        "multiyear_calibration_years": (2022, 2023, 2024),
    }
    assert 2025 not in boundaries["multiyear_calibration_years"]
