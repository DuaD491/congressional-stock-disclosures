"""Fast synthetic dry-run for the MLP seed-robustness driver.

Validates structure and the leakage-relevant invariants without the real DB:
  - one per-seed row per (validation year, seed);
  - the log1p GNB metric is deterministic across seeds within a year;
  - the per-year summary carries the expected comparison columns;
  - the seed resolver always includes the nested default seed 42.
"""
import numpy as np
import pandas as pd

from mlp_seed_robustness import (
    NESTED_DEFAULT_SEED,
    resolve_seeds,
    run_seed_robustness,
    validation_years_for_outer_range,
)
from test_nested_walkforward_selection import _synthetic_events


def test_resolve_seeds_includes_nested_default():
    seeds = resolve_seeds(3)
    assert seeds[:3] == [0, 1, 2]
    assert NESTED_DEFAULT_SEED in seeds
    assert seeds == sorted(set(seeds))  # unique + sorted


def test_validation_years_match_the_requested_outer_range():
    validation_years = validation_years_for_outer_range(
        np.arange(2015, 2026),
        start_test_year=2020,
        end_test_year=2025,
        min_inner_folds=2,
        min_train_years=3,
    )

    assert validation_years == list(range(2018, 2025))


def test_run_seed_robustness_structure_and_gnb_determinism():
    events = _synthetic_events()  # years 2016-2022
    validation_years = [2020, 2021]
    seeds = [0, 1]

    per_seed, summary, skipped = run_seed_robustness(
        events, validation_years, seeds, top_tickers=100, top_names=50
    )

    # One row per (validation year, seed).
    assert len(per_seed) == len(validation_years) * len(seeds)
    assert set(per_seed["validation_year"]) == set(validation_years)
    assert set(per_seed["seed"]) == set(seeds)

    # The GNB metric does not depend on the MLP seed: constant within each year.
    for _, grp in per_seed.groupby("validation_year"):
        assert grp["gnb_top_decile_excess"].nunique() == 1

    # Summary has one row per validation year with the comparison fields.
    assert len(summary) == len(validation_years)
    for col in (
        "gnb_top_decile_excess",
        "mlp_excess_mean",
        "mlp_excess_min",
        "mlp_excess_max",
        "mlp_beats_gnb_seed_share",
        "mlp_seed_mean_beats_gnb",
        "gnb_within_mlp_seed_range",
    ):
        assert col in summary.columns
    assert skipped == []
    # Seed-share is a valid probability.
    assert ((summary["mlp_beats_gnb_seed_share"] >= 0) & (summary["mlp_beats_gnb_seed_share"] <= 1)).all()


def test_run_seed_robustness_accepts_untransformed_gnb():
    events = _synthetic_events()

    per_seed, summary, skipped = run_seed_robustness(
        events,
        [2020],
        [0],
        top_tickers=100,
        top_names=50,
        gnb_setup="gaussian_nb",
    )

    assert len(per_seed) == 1
    assert len(summary) == 1
    assert skipped == []
