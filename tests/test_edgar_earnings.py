"""Tests for the EDGAR fetch parsing and the earnings attribution joins."""
import numpy as np
import pandas as pd
import pytest

from compare_earnings_feature import (
    cramers_v_flag_vs_month,
    decision_summary,
    summarize_flag_outcomes,
)
from earnings_attribution import (
    build_parser as build_attribution_parser,
    flag_event_in_window,
    load_earnings_events,
    spike_day_match,
)
from fetch_edgar_earnings_dates import extract_events, resolve_cik
from ml_core.earnings_features import (
    EARNINGS_FLAG_COL,
    attach_projected_earnings_flag,
    build_earnings_gnb_design_matrices,
    collapse_earnings_cycles,
    load_earnings_event_dates,
    project_next_event,
    projection_quality,
    tilt_selection,
)
from ml_core.data_canon import CANONICAL_SAME_CLOSE_TABLES, CANONICAL_VIX_TABLE


def test_earnings_attribution_defaults_use_canonical_full_year_inputs():
    args = build_attribution_parser().parse_args([])

    assert args.historical_table == CANONICAL_SAME_CLOSE_TABLES["historical"]
    assert args.live_table == CANONICAL_SAME_CLOSE_TABLES["live"]
    assert args.vix_table == CANONICAL_VIX_TABLE
    assert (args.start_test_year, args.end_test_year) == (2020, 2025)
    assert args.gnb_variant == "baseline"

    log1p = build_attribution_parser().parse_args(
        ["--gnb-variant", "log1p"]
    )
    assert log1p.gnb_variant == "log1p"


# --- fetcher parsing ---------------------------------------------------------

def test_extract_events_filters_forms_dates_and_flags_results_8k():
    payload = {
        "form": ["10-Q", "8-K", "8-K", "4", "10-K/A", "10-Q"],
        "filingDate": ["2020-05-01", "2020-05-05", "2021-02-01", "2020-06-01", "2020-03-01", "2013-05-01"],
        "items": ["", "2.02,9.01", "5.02", "", "", ""],
    }
    events = extract_events(payload)
    forms = [e["form"] for e in events]
    assert "4" not in forms                       # non-earnings form dropped
    assert not any(e["filing_date"] < "2014-01-01" for e in events)  # old row dropped
    results = [e for e in events if e["is_results_8k"] == 1]
    assert len(results) == 1 and results[0]["filing_date"] == "2020-05-05"
    other_8k = [e for e in events if e["form"] == "8-K" and e["is_results_8k"] == 0]
    assert len(other_8k) == 1                     # personnel 8-K kept but not flagged


def test_resolve_cik_handles_class_share_punctuation():
    mapping = {"BRK-B": 1067983, "AAPL": 320193}
    assert resolve_cik("AAPL", mapping) == 320193
    assert resolve_cik("BRK.B", mapping) == 1067983
    assert resolve_cik("ZZZ", mapping) is None


# --- attribution joins -------------------------------------------------------

def test_flag_event_in_window_inclusive_bounds():
    frame = pd.DataFrame(
        {
            "ticker_normalized": ["AAA", "AAA", "BBB"],
            "entry_date": pd.to_datetime(["2022-01-10", "2022-03-01", "2022-01-10"]),
            "exit_date": pd.to_datetime(["2022-02-08", "2022-03-29", "2022-02-08"]),
        }
    )
    events = {"AAA": np.array([np.datetime64("2022-02-08")])}  # on the exit day exactly
    flags = flag_event_in_window(frame, events)
    assert flags.tolist() == [True, False, False]  # inclusive end; BBB has no events


def test_spike_day_match_synthetic():
    cal = pd.DatetimeIndex(pd.bdate_range("2022-01-03", periods=30))
    px = np.full(30, 100.0)
    px[10:] = 110.0                                # +10% jump ON session index 10
    lookup = {("historical", "AAA"): pd.Series(px, index=cal)}
    sel = pd.DataFrame([{
        "ticker_normalized": "AAA", "row_source": "historical", "security_id": np.nan,
        "entry_date": cal[0] - pd.Timedelta(days=1), "excess_return_20d": 0.08, "test_year": 2022,
    }])
    hit = {"AAA": np.array([cal[10].to_datetime64()])}   # event exactly on the jump day
    miss = {"AAA": np.array([cal[3].to_datetime64()])}   # event far from the jump

    m_hit = spike_day_match(sel, lookup, hit)
    assert bool(m_hit.iloc[0]["spike_matches_event"])
    assert m_hit.iloc[0]["n_event_days_in_window"] == 1
    assert m_hit.iloc[0]["chance_match_share"] == pytest.approx(3 / 20)

    m_miss = spike_day_match(sel, lookup, miss)
    assert not bool(m_miss.iloc[0]["spike_matches_event"])
    assert bool(m_miss.iloc[0]["has_event_in_window"])


def test_earnings_cycle_collapse_removes_release_report_duplicates():
    dates = np.array(
        [
            np.datetime64("2021-01-25"),
            np.datetime64("2021-02-05"),  # same cycle, 11 days later
            np.datetime64("2021-04-26"),
            np.datetime64("2021-05-03"),  # same cycle, 7 days later
        ]
    )

    collapsed = collapse_earnings_cycles(dates)

    np.testing.assert_array_equal(
        collapsed,
        np.array(
            [np.datetime64("2021-01-25"), np.datetime64("2021-04-26")],
            dtype="datetime64[ns]",
        ),
    )


def test_projection_uses_only_events_strictly_before_entry():
    dates = np.array(
        [
            np.datetime64("2021-01-01"),
            np.datetime64("2021-04-01"),
            np.datetime64("2021-07-01"),  # future relative to entry
        ]
    )

    projected = project_next_event(dates, np.datetime64("2021-06-01"))

    assert projected == np.datetime64("2021-06-30")


def test_projected_flag_and_quality_keep_unmapped_rows_but_score_coverage_separately():
    events_map = {
        "AAA": np.array(
            [np.datetime64("2021-01-01"), np.datetime64("2021-04-01")]
        )
    }
    frame = pd.DataFrame(
        {
            "ticker_normalized": ["AAA", "ZZZ"],
            "entry_date": pd.to_datetime(["2021-06-01", "2021-06-01"]),
            "exit_date": pd.to_datetime(["2021-07-05", "2021-07-05"]),
        }
    )

    flagged = attach_projected_earnings_flag(frame, events_map, jitter_days=0)
    quality = projection_quality(flagged, events_map)

    assert flagged[EARNINGS_FLAG_COL].tolist() == [1.0, 0.0]
    assert quality["n"] == 2
    assert quality["mapped_n"] == 1
    assert quality["coverage"] == pytest.approx(0.5)


def test_downstream_event_loaders_exclude_amendments_and_collapse_cycles(tmp_path):
    path = tmp_path / "events.csv"
    pd.DataFrame(
        [
            {"ticker": "AAA", "form": "8-K", "filing_date": "2021-01-25", "is_results_8k": 1},
            {"ticker": "AAA", "form": "8-K/A", "filing_date": "2021-01-27", "is_results_8k": 1},
            {"ticker": "AAA", "form": "10-Q", "filing_date": "2021-02-05", "is_results_8k": 0},
            {"ticker": "AAA", "form": "10-Q/A", "filing_date": "2021-02-08", "is_results_8k": 0},
            {"ticker": "AAA", "form": "8-K", "filing_date": "2021-04-26", "is_results_8k": 1},
        ]
    ).to_csv(path, index=False)

    attribution = load_earnings_events(str(path))["AAA"]
    cadence = load_earnings_event_dates(str(path))["AAA"]

    np.testing.assert_array_equal(
        attribution,
        np.array(
            [
                np.datetime64("2021-01-25"),
                np.datetime64("2021-02-05"),
                np.datetime64("2021-04-26"),
            ],
            dtype="datetime64[ns]",
        ),
    )
    np.testing.assert_array_equal(
        cadence,
        np.array(
            [np.datetime64("2021-01-25"), np.datetime64("2021-04-26")],
            dtype="datetime64[ns]",
        ),
    )


def test_tilt_selection_prefers_flagged_rows_only_within_fixed_score_pool():
    scores = np.arange(40, 0, -1, dtype=float)
    flags = np.zeros(40)
    flags[4] = 1.0   # inside top-12.5% pool, just outside ordinary top 10%
    flags[10] = 1.0  # outside pool and therefore ineligible

    selected = tilt_selection(scores, flags, pool_share=0.125, take_share=0.10)

    assert selected.sum() == 4
    assert selected[4]
    assert not selected[3]  # displaced by the eligible flagged row
    assert not selected[10]


def test_cramers_v_derives_filed_month_from_filed_date():
    frame = pd.DataFrame(
        {
            EARNINGS_FLAG_COL: [0, 1, 0, 1, 0, 1],
            "filed_date": pd.to_datetime(
                [
                    "2020-01-02", "2020-01-03", "2020-02-02",
                    "2020-02-03", "2020-03-02", "2020-03-03",
                ]
            ),
        }
    )

    value = cramers_v_flag_vs_month(frame)

    assert np.isfinite(value)
    assert 0.0 <= value <= 1.0


def test_earnings_decision_uses_unique_inner_validation_years():
    fixed = pd.DataFrame(
        {
            "setup": ["log1p_control", "log1p_earn", "log1p_earn_dup2", "earn_tilt"],
            "mean_test_top_decile_excess": [0.03, 0.031, 0.032, 0.02],
        }
    )
    folds = pd.DataFrame(
        [
            {"outer_test_year": outer, "inner_validation_year": year, "setup": setup,
             "val_top_decile_excess": value}
            for outer in (2023, 2024)
            for year, values in (
                (2020, (0.01, 0.02, 0.03, 0.00)),
                (2021, (0.01, 0.01, 0.00, 0.02)),
            )
            if year < outer
            for setup, value in zip(
                ("log1p_control", "log1p_earn", "log1p_earn_dup2", "earn_tilt"),
                values,
            )
        ]
    )

    result = decision_summary(fixed, folds)

    assert result["log1p_earn_positive_inner_years"] == 1
    assert result["log1p_earn_tied_inner_years"] == 1
    assert result["log1p_earn_dup2_positive_inner_years"] == 1
    assert result["log1p_earn_dup2_negative_inner_years"] == 1
    assert result["earn_tilt_positive_inner_years"] == 1
    assert result["earn_tilt_negative_inner_years"] == 1


def test_earnings_flag_duplication_adds_identical_columns(monkeypatch):
    def fake_base(train, validation, test, *, variant):
        assert variant == "log1p"
        return (
            np.ones((len(train), 1)),
            np.ones((len(validation), 1)),
            np.ones((len(test), 1)),
            ["base"],
        )

    monkeypatch.setattr(
        "ml_core.earnings_features.build_gnb_design_matrices",
        fake_base,
    )
    train = pd.DataFrame({EARNINGS_FLAG_COL: [0.0, 1.0, 0.0, 1.0]})
    validation = pd.DataFrame({EARNINGS_FLAG_COL: [0.0, 1.0]})

    train_x, validation_x, _, names = build_earnings_gnb_design_matrices(
        train,
        validation,
        validation,
        include_flag=True,
        flag_copies=2,
    )

    np.testing.assert_array_equal(train_x[:, -2], train_x[:, -1])
    np.testing.assert_array_equal(validation_x[:, -2], validation_x[:, -1])
    assert names[-2:] == [
        f"{EARNINGS_FLAG_COL}__copy1",
        f"{EARNINGS_FLAG_COL}__copy2",
    ]


def test_flag_outcomes_reports_counts_and_good_trade_rates():
    frame = pd.DataFrame(
        {
            "year": [2021, 2022, 2022, 2023, 2023],
            EARNINGS_FLAG_COL: [1, 1, 1, 0, 0],
            "label_excess_20d": [1, 1, 0, 1, 0],
            "excess_return_20d": [0.2, 0.1, -0.1, 0.2, -0.2],
        }
    )

    result = summarize_flag_outcomes(frame, start_year=2022, end_year=2023)
    indexed = result.set_index("projected_flag")

    assert indexed.loc[1, "trades"] == 2
    assert indexed.loc[1, "good_trades"] == 1
    assert indexed.loc[1, "good_trade_rate"] == pytest.approx(0.5)
    assert indexed.loc[0, "trades"] == 2
    assert indexed.loc[0, "good_trades"] == 1
