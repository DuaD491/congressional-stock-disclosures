"""Point-in-time correctness of the event-level feature builders."""
import numpy as np
import pandas as pd
import pytest

from build_baseline_events import (
    add_co_trade_counts,
    add_politician_skill_scores,
    add_prior_counts,
    parse_trade_size,
)


# --- parse_trade_size --------------------------------------------------------

def test_parse_trade_size_range():
    low, high, mid = parse_trade_size("$1,001 - $15,000")
    assert (low, high, mid) == (1001.0, 15000.0, (1001.0 + 15000.0) / 2)


@pytest.mark.parametrize("value", [None, "", "  ", "$5,000", "abc - def"])
def test_parse_trade_size_invalid(value):
    assert parse_trade_size(value) == (None, None, None)


# --- prior counts ------------------------------------------------------------

def make_events(rows):
    frame = pd.DataFrame(rows)
    frame["traded_date"] = pd.to_datetime(frame["traded_date"])
    frame["filed_date"] = pd.to_datetime(frame["filed_date"])
    return frame


def test_prior_counts_are_strictly_before_filing():
    events = make_events(
        [
            {"source_purchase_id": 1, "name": "A", "ticker_normalized": "X",
             "traded_date": "2021-01-01", "filed_date": "2021-01-10"},
            {"source_purchase_id": 2, "name": "B", "ticker_normalized": "X",
             "traded_date": "2021-02-01", "filed_date": "2021-02-10"},
            {"source_purchase_id": 3, "name": "A", "ticker_normalized": "X",
             "traded_date": "2022-05-01", "filed_date": "2022-05-10"},
        ]
    )
    out = add_prior_counts(events).set_index("source_purchase_id")
    assert out.loc[1, "ticker_prior_trades"] == 0
    assert out.loc[2, "ticker_prior_trades"] == 1
    assert out.loc[3, "ticker_prior_trades"] == 2
    # 1-year window: row 3 filed 2022-05-10; both earlier filings are >365d old.
    assert out.loc[3, "ticker_prior_trades_1y"] == 0
    assert out.loc[2, "ticker_prior_trades_1y"] == 1
    assert out.loc[1, "name_prior_trades"] == 0
    assert out.loc[3, "name_prior_trades"] == 1
    assert out.loc[3, "name_ticker_prior_trades"] == 1


def test_prior_counts_same_day_filing_not_counted_in_1y():
    events = make_events(
        [
            {"source_purchase_id": 1, "name": "A", "ticker_normalized": "X",
             "traded_date": "2021-01-01", "filed_date": "2021-01-10"},
            {"source_purchase_id": 2, "name": "B", "ticker_normalized": "X",
             "traded_date": "2021-01-02", "filed_date": "2021-01-10"},
        ]
    )
    out = add_prior_counts(events).set_index("source_purchase_id")
    # Same filed day is NOT strictly before, so the 1y window excludes it.
    assert out.loc[1, "ticker_prior_trades_1y"] == 0
    assert out.loc[2, "ticker_prior_trades_1y"] == 0


# --- co-trade counts ----------------------------------------------------------

def test_co_trade_counts_require_public_filing_before_own_filing():
    events = make_events(
        [
            # B traded one day before A and filed BEFORE A filed -> visible.
            {"source_purchase_id": 1, "name": "A", "ticker_normalized": "X",
             "traded_date": "2021-03-10", "filed_date": "2021-03-20"},
            {"source_purchase_id": 2, "name": "B", "ticker_normalized": "X",
             "traded_date": "2021-03-09", "filed_date": "2021-03-12"},
            # C traded in window but filed AFTER A filed -> not public-known.
            {"source_purchase_id": 3, "name": "C", "ticker_normalized": "X",
             "traded_date": "2021-03-11", "filed_date": "2021-04-01"},
            # D traded outside the +-5 day window.
            {"source_purchase_id": 4, "name": "D", "ticker_normalized": "X",
             "traded_date": "2021-02-01", "filed_date": "2021-02-05"},
        ]
    )
    out = add_co_trade_counts(events).set_index("source_purchase_id")
    assert out.loc[1, "co_trade_count_5d_public_known"] == 1  # only B
    assert out.loc[2, "co_trade_count_5d_public_known"] == 0  # nobody filed before 03-12


# --- politician skill scores ---------------------------------------------------

def skill_events(rows):
    frame = make_events(rows)
    frame["exit_date"] = pd.to_datetime(frame["exit_date"])
    return frame


def test_politician_skill_uses_only_completed_disclosed_trades():
    events = skill_events(
        [
            # Prior winning trade, exited and filed well before the next filing.
            {"source_purchase_id": 1, "name": "A", "ticker_normalized": "X",
             "traded_date": "2020-01-02", "filed_date": "2020-01-10",
             "exit_date": "2020-02-10", "label_excess_20d": 1, "excess_return_20d": 0.05},
            # Prior trade whose exit is AFTER the next filing date -> outcome unknown.
            {"source_purchase_id": 2, "name": "A", "ticker_normalized": "Y",
             "traded_date": "2021-05-20", "filed_date": "2021-05-25",
             "exit_date": "2021-07-01", "label_excess_20d": 1, "excess_return_20d": 0.10},
            # Current trade filed 2021-06-15.
            {"source_purchase_id": 3, "name": "A", "ticker_normalized": "Z",
             "traded_date": "2021-06-01", "filed_date": "2021-06-15",
             "exit_date": "2021-07-20", "label_excess_20d": 0, "excess_return_20d": -0.02},
        ]
    )
    out = add_politician_skill_scores(events).set_index("source_purchase_id")
    row = out.loc[3]
    # Only trade 1 counts: trade 2's exit (2021-07-01) is after 2021-06-15.
    assert row["politician_prior_known_trades_disclosure"] == 1
    assert row["politician_prior_win_rate_disclosure"] == 1.0
    # Shrinkage toward 0.5 with k=10: (1 + 0.5*10) / (1 + 10).
    assert row["politician_skill_score_disclosure"] == pytest.approx(6.0 / 11.0)


def test_politician_skill_neutral_with_no_history():
    events = skill_events(
        [
            {"source_purchase_id": 1, "name": "A", "ticker_normalized": "X",
             "traded_date": "2021-01-02", "filed_date": "2021-01-10",
             "exit_date": "2021-02-10", "label_excess_20d": 1, "excess_return_20d": 0.05},
        ]
    )
    out = add_politician_skill_scores(events).set_index("source_purchase_id")
    assert out.loc[1, "politician_skill_score_disclosure"] == 0.5
    assert out.loc[1, "politician_prior_known_trades_disclosure"] == 0


def test_politician_skill_trade_side_stricter_than_disclosure_side():
    events = skill_events(
        [
            # Completed prior trade, disclosed before the current FILING but
            # traded AFTER the current trade's TRADED date.
            {"source_purchase_id": 1, "name": "A", "ticker_normalized": "X",
             "traded_date": "2021-03-15", "filed_date": "2021-03-20",
             "exit_date": "2021-04-20", "label_excess_20d": 1, "excess_return_20d": 0.04},
            {"source_purchase_id": 2, "name": "A", "ticker_normalized": "Y",
             "traded_date": "2021-03-01", "filed_date": "2021-06-01",
             "exit_date": "2021-07-01", "label_excess_20d": 0, "excess_return_20d": -0.01},
        ]
    )
    out = add_politician_skill_scores(events).set_index("source_purchase_id")
    row = out.loc[2]
    # Disclosure side: trade 1 filed+exited before 2021-06-01 -> counted.
    assert row["politician_prior_known_trades_disclosure"] == 1
    # Trade side additionally requires traded before 2021-03-01 -> excluded.
    assert row["politician_prior_known_trades_trade"] == 0
    assert row["politician_skill_score_trade"] == 0.5
