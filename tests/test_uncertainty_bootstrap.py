"""Tests for the clustered/block-bootstrap uncertainty helpers."""
import numpy as np
import pandas as pd
import pytest

from uncertainty_bootstrap import (
    build_parser,
    cluster_bootstrap_ci,
    equal_year_pooled_ci,
    moving_block_ci,
    paired_diff_bootstrap,
    paired_summary,
    top_mask,
    validation_threshold_mask,
)
from ml_core.data_canon import (
    CANONICAL_NEXT_CLOSE_TABLES,
    CANONICAL_SAME_CLOSE_TABLES,
    CANONICAL_VIX_TABLE,
)


def test_uncertainty_defaults_use_canonical_full_year_inputs():
    args = build_parser().parse_args([])

    assert args.historical_table_same == CANONICAL_SAME_CLOSE_TABLES["historical"]
    assert args.live_table_same == CANONICAL_SAME_CLOSE_TABLES["live"]
    assert args.historical_table_next == CANONICAL_NEXT_CLOSE_TABLES["historical"]
    assert args.live_table_next == CANONICAL_NEXT_CLOSE_TABLES["live"]
    assert args.vix_table == CANONICAL_VIX_TABLE
    assert (args.start_test_year, args.end_test_year) == (2020, 2025)
    assert args.primary_variant == "baseline"

    log1p = build_parser().parse_args(["--primary-variant", "log1p"])
    assert log1p.primary_variant == "log1p"


def test_cluster_bootstrap_ci_is_deterministic_and_brackets_the_mean():
    rng = np.random.default_rng(0)
    values = rng.normal(0.02, 0.05, 400)
    clusters = np.repeat(np.arange(100), 4)  # 100 clusters of 4

    lo1, hi1, n = cluster_bootstrap_ci(values, clusters, n_boot=500, seed=7)
    lo2, hi2, _ = cluster_bootstrap_ci(values, clusters, n_boot=500, seed=7)

    assert (lo1, hi1) == (lo2, hi2)          # seeded determinism
    assert n == 100
    assert lo1 < values.mean() < hi1         # CI brackets the sample mean
    assert hi1 - lo1 < 0.05                  # sane width at this n


def test_cluster_bootstrap_widens_when_values_are_cluster_correlated():
    rng = np.random.default_rng(1)
    cluster_effects = rng.normal(0.0, 0.05, 50)
    values = np.repeat(cluster_effects, 8)   # 400 rows, fully correlated within cluster
    clusters = np.repeat(np.arange(50), 8)
    naive = np.arange(400)                   # treats every row as its own cluster

    lo_c, hi_c, _ = cluster_bootstrap_ci(values, clusters, n_boot=500, seed=3)
    lo_n, hi_n, _ = cluster_bootstrap_ci(values, naive, n_boot=500, seed=3)

    assert (hi_c - lo_c) > (hi_n - lo_n) * 1.5  # clustering must widen the CI


def test_paired_diff_bootstrap_centers_on_the_observed_difference():
    values = np.array([0.10] * 10 + [0.00] * 90)      # picks earn 10%, rest 0
    clusters = np.arange(100).astype(str)
    log_mask = np.array([True] * 10 + [False] * 90)
    base_mask = np.array([False] * 90 + [True] * 10)  # baseline picks earn 0

    lo, hi = paired_diff_bootstrap(
        [(values, clusters, base_mask, log_mask)], n_boot=400, seed=5)

    assert lo <= 0.10 <= hi or (hi - 0.10) < 0.02  # centered near +10pp
    assert lo > 0.0                                # clearly positive here


def test_paired_summary_counts_wins_and_reports_unadjusted_binomial():
    per_year = pd.DataFrame({
        "test_year": [2022, 2023, 2024, 2025, 2026],
        "baseline_excess": [0.01, 0.02, 0.03, 0.02, 0.01],
        "log1p_excess":    [0.02, 0.03, 0.04, 0.03, 0.02],
    })

    row = paired_summary(per_year, "all years", per_year["test_year"].tolist())

    assert row["log1p_wins"] == 5
    assert row["mean_paired_diff"] == pytest.approx(0.01)
    assert row["binomial_p_unadjusted"] == pytest.approx(0.0625)  # 2*(0.5^5)


def test_equal_year_pooled_ci_matches_headline_estimand():
    # Year A mean 0.10 (tight), year B mean 0.00 (tight): equal-year mean 0.05
    rng = np.random.default_rng(2)
    year_a = (rng.normal(0.10, 0.01, 200), np.arange(200) % 50)
    year_b = (rng.normal(0.00, 0.01, 600), np.arange(600) % 150)

    lo, hi = equal_year_pooled_ci([year_a, year_b], n_boot=400, seed=9)

    # Pick-weighted pooling would center near 0.025; equal-year centers at 0.05.
    assert lo < 0.05 < hi
    assert lo > 0.035  # clearly excludes the pick-weighted center


def test_moving_block_ci_is_deterministic_and_brackets_the_mean():
    rng = np.random.default_rng(4)
    values = rng.normal(0.03, 0.05, 300)
    dates = np.array(
        [np.datetime64("2022-01-01") + np.timedelta64(int(d), "D")
         for d in rng.integers(0, 340, 300)]
    )

    lo1, hi1, n_blocks = moving_block_ci(values, dates, n_boot=400, seed=11)
    lo2, hi2, _ = moving_block_ci(values, dates, n_boot=400, seed=11)

    assert (lo1, hi1) == (lo2, hi2)
    assert n_blocks >= 12                    # ~year span / 28 days
    assert lo1 < values.mean() < hi1


def test_moving_block_ci_short_span_does_not_collapse_to_a_point():
    # A 60-day span (3 blocks) must still retain honest width.
    rng = np.random.default_rng(6)
    values = rng.normal(0.04, 0.12, 33)
    dates = np.array(
        [np.datetime64("2026-01-05") + np.timedelta64(int(d), "D")
         for d in rng.integers(0, 60, 33)]
    )

    lo, hi, _ = moving_block_ci(values, dates, n_boot=400, seed=13)

    assert hi - lo > 0.02  # not implausibly narrow for n=33, std 12%


def test_moving_block_ci_refuses_spans_under_three_blocks():
    # v2 produced a degenerate interval for partial 2026 (2 blocks);
    # v3 reports NO interval instead of a misleading one.
    rng = np.random.default_rng(8)
    values = rng.normal(0.04, 0.12, 33)
    dates = np.array(
        [np.datetime64("2026-01-05") + np.timedelta64(int(d), "D")
         for d in rng.integers(0, 40, 33)]  # ~40-day span -> 2 blocks
    )

    lo, hi, n_blocks = moving_block_ci(values, dates, n_boot=100, seed=8)

    assert n_blocks < 3
    assert np.isnan(lo) and np.isnan(hi)


def test_validation_threshold_mask_uses_only_validation_scores():
    validation_scores = np.arange(100, dtype=float)   # q90 = 89.1
    test_scores = np.array([50.0, 89.0, 89.2, 120.0])

    mask = validation_threshold_mask(validation_scores, test_scores)

    assert mask.tolist() == [False, False, True, True]
    # deployable: threshold fixed before the test year; share need not be 10%
    assert mask.mean() == pytest.approx(0.5)


def test_top_mask_matches_shared_quantile_rule():
    scores = np.arange(50, dtype=float)

    mask = top_mask(scores)

    assert mask.sum() == (scores >= np.quantile(scores, 0.9)).sum()
