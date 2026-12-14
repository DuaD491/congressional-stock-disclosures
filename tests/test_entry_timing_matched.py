"""Tests for the corrected matched-intersection entry-timing comparison."""
import numpy as np
import pandas as pd
import pytest

from compare_entry_timing_matched import (
    check_matched_coverage,
    check_shift_invariant,
    decompose_year,
    matched_intersection,
    top_decile_mask,
)


def _matched(rows) -> pd.DataFrame:
    return pd.DataFrame(
        rows,
        columns=[
            "row_source", "source_purchase_id", "filed_date_same",
            "entry_date_same", "entry_date_next",
        ],
    )


def test_invariant_accepts_equal_and_one_step_shifts():
    ok = _matched([
        ("historical", 1, "2022-01-01", "2022-01-03", "2022-01-03"),  # weekend filing
        ("historical", 2, "2022-01-03", "2022-01-03", "2022-01-04"),  # trading-day filing
    ])

    violations = check_shift_invariant(ok)

    assert violations.empty


def test_invariant_rejects_next_entry_earlier_than_same():
    stale = _matched([
        # Known invalid signature: same-close entry is a year late.
        ("live", 1901, "2024-03-12", "2025-03-11", "2024-03-13"),
    ])

    with pytest.raises(SystemExit, match="shift invariant violated"):
        check_shift_invariant(stale)


def test_invariant_rejects_shift_not_anchored_on_filing_date():
    weird = _matched([
        # entries differ but same-close did NOT enter on the filing date
        ("historical", 3, "2022-01-03", "2022-01-05", "2022-01-06"),
    ])

    with pytest.raises(SystemExit, match="shift invariant violated"):
        check_shift_invariant(weird)


def test_matched_intersection_requires_labels_on_both_sides():
    cols = ["row_source", "source_purchase_id", "filed_date", "year",
            "entry_date", "label_excess_20d", "excess_return_20d"]
    same = pd.DataFrame(
        [["historical", 1, "2022-01-03", 2022, "2022-01-03", 1, 0.10],
         ["historical", 2, "2022-01-04", 2022, "2022-01-04", 0, -0.05]],
        columns=cols,
    )
    nxt = pd.DataFrame(
        [["historical", 1, "2022-01-03", 2022, "2022-01-04", 1, 0.08],
         ["historical", 2, "2022-01-04", 2022, "2022-01-05", None, None]],
        columns=cols,
    )

    matched = matched_intersection(same, nxt)

    assert len(matched) == 1  # row 2 dropped: unlabeled in the next arm
    assert matched.iloc[0]["source_purchase_id"] == 1


def test_coverage_check_catches_missing_chamber_block():
    """The first run silently dropped Senate live rows (house-only rebuild);
    coverage per row_source must abort instead."""
    cols = ["row_source", "source_purchase_id", "filed_date", "year",
            "entry_date", "label_excess_20d", "excess_return_20d"]
    same = pd.DataFrame(
        [["historical", i, "2022-01-03", 2022, "2022-01-03", 1, 0.1] for i in range(10)]
        + [["live", 100 + i, "2024-01-03", 2024, "2024-01-03", 1, 0.1] for i in range(10)],
        columns=cols,
    )
    # next arm only has the historical rows -> live matched share = 0
    nxt = same[same["row_source"] == "historical"].copy()
    matched = matched_intersection(same, nxt)

    with pytest.raises(SystemExit, match="matched coverage below threshold"):
        check_matched_coverage(same, matched, min_share=0.90)

    full = matched_intersection(same, same.copy())
    coverage = check_matched_coverage(same, full, min_share=0.90)
    assert (coverage["matched_share"] == 1.0).all()


def test_top_decile_mask_matches_metrics_quantile_rule():
    scores = np.arange(20, dtype=float)

    mask = top_decile_mask(scores)

    cutoff = np.quantile(scores, 0.9)
    np.testing.assert_array_equal(mask, scores >= cutoff)


def test_decompose_year_separates_execution_and_ranking_effects():
    cols = ["row_source", "source_purchase_id", "excess_return_20d"]
    # 10 events; same-arm scores pick id 9; next-arm scores pick id 0.
    same_test = pd.DataFrame(
        [["historical", i, 0.10 if i == 9 else 0.0] for i in range(10)], columns=cols
    )
    next_test = pd.DataFrame(
        [["historical", i, 0.02 if i == 9 else (0.05 if i == 0 else 0.0)] for i in range(10)],
        columns=cols,
    )
    same_scores = np.arange(10, dtype=float)          # top decile -> id 9
    next_scores = np.arange(10, 0, -1, dtype=float)   # top decile -> id 0

    d = decompose_year(same_test, next_test, same_scores, next_scores)

    assert d["same_picks_same_windows"] == pytest.approx(0.10)
    assert d["same_picks_next_windows"] == pytest.approx(0.02)   # id 9 repriced
    assert d["next_model_next_windows"] == pytest.approx(0.05)   # id 0
    assert d["execution_effect"] == pytest.approx(-0.08)
    assert d["ranking_effect"] == pytest.approx(0.03)
    assert d["top_decile_jaccard"] == pytest.approx(0.0)
    assert d["picks"] == 1
