"""Tests for the combined-dataset point-in-time enrichment (ml_core.point_in_time).

Covers the four properties the 2023/2024 fix must satisfy:
  - no look-ahead (a prior trade counts only once its outcome is knowable),
  - cross-boundary history (live rows see prior historical trades),
  - name matching across the two sources' formats,
  - the 365-day ticker window.
"""
import numpy as np
import pandas as pd
import pytest

from ml_core.point_in_time import (
    POLITICIAN_SKILL_NEUTRAL_RATE,
    compute_politician_history,
    compute_ticker_prior_trades_1y,
    enrich_combined_history,
    politician_name_key,
)


def make_events(rows: list[dict]) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    for col in ("filed_date", "traded_date", "exit_date"):
        if col in frame.columns:
            frame[col] = pd.to_datetime(frame[col])
    if "ticker_normalized" not in frame.columns:
        frame["ticker_normalized"] = "X"
    if "row_source" not in frame.columns:
        frame["row_source"] = "historical"
    return frame


# --- name matching -----------------------------------------------------------

def test_name_key_bridges_source_formats():
    # Historical "Last, First" and live "Hon. First Last" must collide.
    assert politician_name_key("Roberts, Pat") == politician_name_key("Hon. Pat Roberts")
    assert politician_name_key("Green, Mark") == politician_name_key("Hon. Mark Green")
    # Middle initials / titles are stripped, token order normalized.
    assert politician_name_key("Collins, Susan M.") == politician_name_key("Susan Collins")
    # Duplicated tokens from parsing must not create a separate identity.
    assert politician_name_key("Hon. Scott Scott Franklin") == politician_name_key("Scott Franklin")


def test_name_key_separates_different_people():
    assert politician_name_key("Roberts, Pat") != politician_name_key("Collins, Susan")


def test_name_key_blank_is_nan():
    assert politician_name_key("") is np.nan or pd.isna(politician_name_key(""))
    assert pd.isna(politician_name_key(None))


def test_blank_names_are_not_pooled():
    # Two different blank-name rows must not share history.
    events = make_events(
        [
            {"source_purchase_id": 1, "name": "", "filed_date": "2020-01-10",
             "traded_date": "2020-01-01", "exit_date": "2020-02-10",
             "label_excess_20d": 1, "excess_return_20d": 0.05},
            {"source_purchase_id": 2, "name": "", "filed_date": "2020-06-10",
             "traded_date": "2020-06-01", "exit_date": "2020-07-10",
             "label_excess_20d": 0, "excess_return_20d": -0.02},
        ]
    )
    out = compute_politician_history(events, name_keys=events["name"].map(politician_name_key))
    out = out.set_index("source_purchase_id")
    assert out.loc[2, "politician_prior_known_trades_disclosure"] == 0
    assert out.loc[2, "politician_skill_score_disclosure"] == POLITICIAN_SKILL_NEUTRAL_RATE


# --- no look-ahead -----------------------------------------------------------

def test_disclosure_side_requires_exit_before_current_filing():
    # Prior trade A's outcome (exit 2020-02-05) is not known at B's filing
    # (2020-01-20), so A must not count for B; it does count for C (2020-03-01).
    events = make_events(
        [
            {"source_purchase_id": 1, "name": "P", "filed_date": "2020-01-05",
             "traded_date": "2020-01-01", "exit_date": "2020-02-05",
             "label_excess_20d": 1, "excess_return_20d": 0.05},
            {"source_purchase_id": 2, "name": "P", "filed_date": "2020-01-20",
             "traded_date": "2020-01-15", "exit_date": "2020-02-20",
             "label_excess_20d": 1, "excess_return_20d": 0.04},
            {"source_purchase_id": 3, "name": "P", "filed_date": "2020-03-01",
             "traded_date": "2020-02-25", "exit_date": "2020-03-30",
             "label_excess_20d": 1, "excess_return_20d": 0.02},
        ]
    )
    out = compute_politician_history(events, name_keys=events["name"]).set_index("source_purchase_id")
    # Row 2 (filed 2020-01-20): row 1's exit (2020-02-05) is not yet known -> 0.
    assert out.loc[2, "politician_prior_known_trades_disclosure"] == 0
    assert out.loc[2, "politician_skill_score_disclosure"] == POLITICIAN_SKILL_NEUTRAL_RATE
    # Row 3 (filed 2020-03-01): both prior exits are known (02-05, 02-20) -> 2 wins.
    assert out.loc[3, "politician_prior_known_trades_disclosure"] == 2
    assert out.loc[
        3, "politician_prior_mean_excess_return_disclosure"
    ] == pytest.approx(0.045)
    # shrinkage k=10: (2 + 0.5*10)/(2+10).
    assert out.loc[3, "politician_skill_score_disclosure"] == pytest.approx(7.0 / 12.0)


def test_trade_side_stricter_than_disclosure_side():
    # Prior A is disclosed+exited before B's filing, but A traded AFTER B traded.
    events = make_events(
        [
            {"source_purchase_id": 1, "name": "P", "filed_date": "2020-02-01",
             "traded_date": "2020-01-25", "exit_date": "2020-03-01",
             "label_excess_20d": 1, "excess_return_20d": 0.05},
            {"source_purchase_id": 2, "name": "P", "filed_date": "2020-06-01",
             "traded_date": "2020-01-10", "exit_date": "2020-07-01",
             "label_excess_20d": 0, "excess_return_20d": -0.02},
        ]
    )
    out = compute_politician_history(events, name_keys=events["name"]).set_index("source_purchase_id")
    # Disclosure side: A counts (filed+exit before 2020-06-01).
    assert out.loc[2, "politician_prior_known_trades_disclosure"] == 1
    # Trade side: A traded 2020-01-25, B traded 2020-01-10 -> A not before B.
    assert out.loc[2, "politician_prior_known_trades_trade"] == 0
    assert out.loc[2, "politician_skill_score_trade"] == POLITICIAN_SKILL_NEUTRAL_RATE


# --- cross-boundary history --------------------------------------------------

def test_live_row_sees_prior_historical_trade():
    events = make_events(
        [
            {"source_purchase_id": 100, "name": "Smith, John", "filed_date": "2023-06-01",
             "traded_date": "2023-05-20", "exit_date": "2023-07-01",
             "label_excess_20d": 1, "excess_return_20d": 0.06, "row_source": "historical"},
            {"source_purchase_id": 5, "name": "Hon. John Smith", "filed_date": "2024-02-01",
             "traded_date": "2024-01-20", "exit_date": "2024-03-01",
             "label_excess_20d": 0, "excess_return_20d": -0.01, "row_source": "live_pipeline"},
        ]
    )
    out = enrich_combined_history(events).set_index("source_purchase_id")
    live = out.loc[5]
    # The live row inherits the historical trade as prior history.
    assert live["politician_prior_known_trades_disclosure"] == 1
    assert live["politician_skill_score_disclosure"] == pytest.approx(6.0 / 11.0)
    assert live["politician_skill_score_disclosure"] != POLITICIAN_SKILL_NEUTRAL_RATE


def test_ticker_count_spans_boundary():
    events = make_events(
        [
            {"source_purchase_id": 1, "name": "A", "ticker_normalized": "ZZ",
             "filed_date": "2023-10-01", "traded_date": "2023-09-20", "exit_date": "2023-11-01",
             "label_excess_20d": 1, "excess_return_20d": 0.03, "row_source": "historical"},
            {"source_purchase_id": 2, "name": "B", "ticker_normalized": "ZZ",
             "filed_date": "2024-01-15", "traded_date": "2024-01-05", "exit_date": "2024-02-15",
             "label_excess_20d": 0, "excess_return_20d": -0.01, "row_source": "live_pipeline"},
        ]
    )
    out = enrich_combined_history(events).set_index("source_purchase_id")
    # The live row sees the historical ZZ trade (filed 96 days earlier).
    assert out.loc[2, "ticker_prior_trades_1y"] == 1
    assert out.loc[1, "ticker_prior_trades_1y"] == 0


# --- 365-day ticker window ---------------------------------------------------

def test_ticker_365_day_window_boundaries():
    events = make_events(
        [
            {"source_purchase_id": 1, "ticker_normalized": "T", "filed_date": "2020-06-10"},
            {"source_purchase_id": 2, "ticker_normalized": "T", "filed_date": "2021-01-01"},
            {"source_purchase_id": 3, "ticker_normalized": "T", "filed_date": "2021-12-01"},  # future
            {"source_purchase_id": 4, "ticker_normalized": "T", "filed_date": "2021-06-15"},  # current
        ]
    )
    counts = compute_ticker_prior_trades_1y(events)
    events = events.assign(c=counts).set_index("source_purchase_id")
    # Current 2021-06-15: window [2020-06-15, 2021-06-15).
    #  - 2020-06-10 is 5 days before the window start -> excluded
    #  - 2021-01-01 is inside -> counted
    #  - 2021-12-01 is in the future -> excluded
    assert events.loc[4, "c"] == 1


def test_ticker_window_excludes_same_and_future_filings():
    events = make_events(
        [
            {"source_purchase_id": 1, "ticker_normalized": "T", "filed_date": "2021-03-01"},
            {"source_purchase_id": 2, "ticker_normalized": "T", "filed_date": "2021-03-01"},  # same day
            {"source_purchase_id": 3, "ticker_normalized": "T", "filed_date": "2021-04-01"},
        ]
    )
    counts = compute_ticker_prior_trades_1y(events).to_numpy()
    # Same-day filings are not "prior" (strictly before); 04-01 sees both 03-01 rows.
    assert counts[0] == 0 and counts[1] == 0
    assert counts[2] == 2


def test_ticker_window_separates_tickers():
    events = make_events(
        [
            {"source_purchase_id": 1, "ticker_normalized": "A", "filed_date": "2021-01-01"},
            {"source_purchase_id": 2, "ticker_normalized": "B", "filed_date": "2021-06-01"},
        ]
    )
    counts = compute_ticker_prior_trades_1y(events).to_numpy()
    assert counts.tolist() == [0, 0]


# --- broader ticker universe (item 1) ----------------------------------------

def test_ticker_universe_counts_unlabeled_prior_disclosures():
    # The scored frame is label-filtered; the universe is not. An unlabeled
    # prior purchase of the same ticker must still count.
    scored = make_events(
        [
            {"source_purchase_id": 2, "ticker_normalized": "Q", "filed_date": "2021-03-01"},
        ]
    )
    universe = make_events(
        [
            {"source_purchase_id": 1, "ticker_normalized": "Q", "filed_date": "2021-01-01"},  # unlabeled, not in scored
            {"source_purchase_id": 2, "ticker_normalized": "Q", "filed_date": "2021-03-01"},
        ]
    )
    self_count = compute_ticker_prior_trades_1y(scored)
    universe_count = compute_ticker_prior_trades_1y(scored, universe=universe)
    # Without the universe the scored row sees no prior; with it, the unlabeled
    # 2021-01-01 disclosure (59 days earlier) counts.
    assert int(self_count.iloc[0]) == 0
    assert int(universe_count.iloc[0]) == 1


def test_ticker_universe_respects_365_day_window():
    scored = make_events(
        [{"source_purchase_id": 9, "ticker_normalized": "Q", "filed_date": "2021-06-15"}]
    )
    universe = make_events(
        [
            {"source_purchase_id": 1, "ticker_normalized": "Q", "filed_date": "2020-06-10"},  # >365d before -> excluded
            {"source_purchase_id": 2, "ticker_normalized": "Q", "filed_date": "2021-01-01"},  # inside -> counted
            {"source_purchase_id": 3, "ticker_normalized": "Q", "filed_date": "2021-12-01"},  # future -> excluded
            {"source_purchase_id": 9, "ticker_normalized": "Q", "filed_date": "2021-06-15"},
        ]
    )
    count = compute_ticker_prior_trades_1y(scored, universe=universe)
    assert int(count.iloc[0]) == 1


def test_ticker_universe_does_not_inflate_politician_pool():
    # The broader universe is for ticker counts only; politician skill still
    # requires labeled priors. An unlabeled prior must not feed the skill pool.
    frame = make_events(
        [
            {"source_purchase_id": 1, "name": "P", "ticker_normalized": "Q",
             "filed_date": "2020-02-01", "traded_date": "2020-01-20", "exit_date": "2020-03-01",
             "label_excess_20d": np.nan, "excess_return_20d": np.nan},  # unlabeled prior
            {"source_purchase_id": 2, "name": "P", "ticker_normalized": "Q",
             "filed_date": "2020-06-01", "traded_date": "2020-05-20", "exit_date": "2020-07-01",
             "label_excess_20d": 1, "excess_return_20d": 0.03},
        ]
    )
    out = compute_politician_history(frame, name_keys=frame["name"]).set_index("source_purchase_id")
    # Row 2 has no LABELED prior trade, so the skill pool is empty -> neutral.
    assert out.loc[2, "politician_prior_known_trades_disclosure"] == 0
    assert out.loc[2, "politician_skill_score_disclosure"] == POLITICIAN_SKILL_NEUTRAL_RATE
