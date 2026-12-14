import numpy as np
import pandas as pd
import pytest
import sqlite3

from congress_ptr.trade_price_events import (
    _assert_complete_event_consistency,
    _assert_no_orphan_normalized_trades,
)
from ml_core.event_integrity import (
    audit_active_features,
    audit_co_trade_counts,
    audit_event_rows,
    audit_missing_reason_precedence,
    audit_point_in_time_features,
    audit_ticker_prior_exact,
    audit_unresolved_rows,
    expected_market_window,
)
from ml_core.feature_config import BASE_NUMERIC_COLS, DEFAULT_CATEGORICAL_COLS, MOMENTUM_SEPARATE_COLS
from ml_core.event_frame import ensure_feature_columns


def _prices() -> pd.DataFrame:
    dates = pd.bdate_range("2022-01-03", periods=80)
    rows = []
    for ticker, start, step in (("SPY", 100.0, 0.2), ("ABC", 50.0, 0.3)):
        for i, date in enumerate(dates):
            rows.append({"ticker_normalized": ticker, "date": date, "close": start + step * i})
    return pd.DataFrame(rows)


def _valid_event() -> pd.DataFrame:
    prices = _prices()
    spy = prices[prices["ticker_normalized"].eq("SPY")].reset_index(drop=True)
    stock = prices[prices["ticker_normalized"].eq("ABC")].reset_index(drop=True)
    entry_idx = 20
    exit_idx = 40
    stock_return = stock.loc[exit_idx, "close"] / stock.loc[entry_idx, "close"] - 1
    spy_return = spy.loc[exit_idx, "close"] / spy.loc[entry_idx, "close"] - 1
    excess = stock_return - spy_return
    return pd.DataFrame(
        [{
            "source_purchase_id": 1,
            "ticker_normalized": "ABC",
            "filed_date": spy.loc[entry_idx, "date"].date().isoformat(),
            "entry_date": spy.loc[entry_idx, "date"].date().isoformat(),
            "entry_close": stock.loc[entry_idx, "close"],
            "exit_date": spy.loc[exit_idx, "date"].date().isoformat(),
            "exit_close": stock.loc[exit_idx, "close"],
            "forward_return_20d": stock_return,
            "benchmark_entry_date": spy.loc[entry_idx, "date"].date().isoformat(),
            "benchmark_entry_close": spy.loc[entry_idx, "close"],
            "benchmark_exit_date": spy.loc[exit_idx, "date"].date().isoformat(),
            "benchmark_exit_close": spy.loc[exit_idx, "close"],
            "benchmark_return_20d": spy_return,
            "excess_return_20d": excess,
            "label_return_20d": int(stock_return > 0),
            "label_excess_20d": int(excess > 0),
            "price_target_available": 1,
        }]
    )


def test_valid_event_reproduces_without_errors():
    issues = audit_event_rows(_valid_event(), _prices(), source="synthetic")
    assert issues.empty


def test_stock_target_without_spy_label_is_not_an_integrity_error():
    event = _valid_event()
    event.loc[0, "benchmark_entry_date"] = None
    event.loc[0, "benchmark_entry_close"] = np.nan
    event.loc[0, "benchmark_exit_date"] = None
    event.loc[0, "benchmark_exit_close"] = np.nan
    event.loc[0, "benchmark_return_20d"] = np.nan
    event.loc[0, "excess_return_20d"] = np.nan
    event.loc[0, "label_excess_20d"] = np.nan

    issues = audit_event_rows(event, _prices(), source="synthetic")
    assert issues.empty


def test_later_stock_bar_is_rejected_instead_of_substituted():
    event = _valid_event()
    later = pd.to_datetime(event.loc[0, "entry_date"]) + pd.offsets.BDay(1)
    event.loc[0, "entry_date"] = later.date().isoformat()
    event.loc[0, "benchmark_entry_date"] = later.date().isoformat()

    issues = audit_event_rows(event, _prices(), source="synthetic")
    checks = set(issues["check"])
    assert "entry_session" in checks
    assert "benchmark_entry_session" in checks


def test_filing_before_benchmark_history_has_no_valid_market_window():
    benchmark = _prices().query("ticker_normalized == 'SPY'").reset_index(drop=True)
    assert expected_market_window(benchmark, "2021-12-01") is None


def test_complete_live_event_consistency_fails_on_label_error():
    row = _valid_event().iloc[0].to_dict()
    row["missing_reason"] = None
    _assert_complete_event_consistency(row)
    row["label_excess_20d"] = 1 - row["label_excess_20d"]
    with pytest.raises(ValueError, match="label_excess_20d"):
        _assert_complete_event_consistency(row)


def test_live_builder_orphan_guard_fails_closed():
    conn = sqlite3.connect(":memory:")
    conn.executescript(
        """
        CREATE TABLE parsed_transactions (id INTEGER PRIMARY KEY);
        CREATE TABLE trades_normalized (
            id INTEGER PRIMARY KEY,
            parsed_transaction_id INTEGER,
            chamber TEXT,
            exclude_reason TEXT
        );
        INSERT INTO trades_normalized VALUES (1, 999, 'house', NULL);
        """
    )
    with pytest.raises(ValueError, match="no parsed_transaction parent"):
        _assert_no_orphan_normalized_trades(conn)


def _active_feature_row() -> pd.DataFrame:
    row = {column: 0.0 for column in BASE_NUMERIC_COLS + MOMENTUM_SEPARATE_COLS}
    row.update({column: "none" for column in DEFAULT_CATEGORICAL_COLS})
    row.update(
        {
            "source_purchase_id": 1,
            "ticker_normalized": "ABC",
            "filed_date": "2022-02-10",
            "traded_date": "2022-02-05",
            "filed_month": "2",
            "chamber": "house",
            "disclosure_delay_days": 5.0,
            "politician_skill_score_disclosure": 0.5,
            "politician_skill_score_trade": 0.5,
            "politician_prior_win_rate_disclosure": np.nan,
            "politician_prior_win_rate_trade": np.nan,
            "committee_sector_match_count": 0,
            "has_committee_sector_match": 0,
            "committee_sector_match_level": "none",
            "vix_trade_level": 20.0,
            "vix_disclosure_level": 21.0,
        }
    )
    return pd.DataFrame([row])


def test_active_feature_relationships_pass_and_committee_mismatch_fails():
    frame = _active_feature_row()
    assert audit_active_features(frame).empty

    frame.loc[0, "has_committee_sector_match"] = 1
    issues = audit_active_features(frame)
    assert "has_committee_sector_match" in set(issues["check"])


def test_feature_preparation_rejects_negative_delay_instead_of_clipping():
    frame = _active_feature_row()
    frame.loc[0, "disclosure_delay_days"] = -2.0
    with pytest.raises(ValueError, match="instead of clipped"):
        ensure_feature_columns(frame)


def test_active_feature_audit_reports_negative_delay():
    frame = _active_feature_row()
    frame.loc[0, "traded_date"] = "2022-02-12"
    frame.loc[0, "disclosure_delay_days"] = -2.0
    issues = audit_active_features(frame)
    assert "negative_disclosure_delay" in set(issues["check"])


# --- regressions for the five traced audit cases + new checks ---------------

def test_exit_session_off_by_one_is_flagged():
    """HIYS 12185: stored exit one benchmark session late; all exit-derived
    values must be reported, not silently accepted."""
    prices = _prices()
    spy = prices[prices["ticker_normalized"].eq("SPY")].reset_index(drop=True)
    stock = prices[prices["ticker_normalized"].eq("ABC")].reset_index(drop=True)
    event = _valid_event()
    late = 41  # true exit is index 40
    sr = stock.loc[late, "close"] / stock.loc[20, "close"] - 1
    br = spy.loc[late, "close"] / spy.loc[20, "close"] - 1
    event.loc[0, "exit_date"] = spy.loc[late, "date"].date().isoformat()
    event.loc[0, "exit_close"] = stock.loc[late, "close"]
    event.loc[0, "benchmark_exit_date"] = spy.loc[late, "date"].date().isoformat()
    event.loc[0, "benchmark_exit_close"] = spy.loc[late, "close"]
    event.loc[0, "forward_return_20d"] = sr
    event.loc[0, "benchmark_return_20d"] = br
    event.loc[0, "excess_return_20d"] = sr - br
    event.loc[0, "label_return_20d"] = int(sr > 0)
    event.loc[0, "label_excess_20d"] = int(sr - br > 0)
    checks = set(audit_event_rows(event, prices, source="synthetic")["check"])
    assert "exit_session" in checks
    assert "benchmark_exit_session" in checks


def test_missing_exact_exit_session_rejects_substitution():
    """RNMBF 4037: the stock lacks a bar on the exact benchmark exit session;
    the audit must flag it instead of accepting a substituted later price."""
    prices = _prices()
    spy = prices[prices["ticker_normalized"].eq("SPY")].reset_index(drop=True)
    exit_date = spy.loc[40, "date"]
    prices_missing = prices[
        ~(prices["ticker_normalized"].eq("ABC") & prices["date"].eq(exit_date))
    ].reset_index(drop=True)
    issues = audit_event_rows(_valid_event(), prices_missing, source="synthetic")
    assert "exact_stock_sessions" in set(issues["check"])


def test_labeled_row_with_trade_after_filing_is_flagged():
    """SONY 10209: a labeled row whose trade date follows its filing date."""
    event = _valid_event()
    filed = pd.to_datetime(event.loc[0, "filed_date"])
    event.loc[0, "traded_date"] = (filed + pd.Timedelta(days=10)).date().isoformat()
    issues = audit_event_rows(event, _prices(), source="synthetic")
    assert "labeled_negative_delay" in set(issues["check"])


def test_pre_entry_returns_are_reproduced():
    prices = _prices()
    stock = prices[prices["ticker_normalized"].eq("ABC")].reset_index(drop=True)
    correct = stock.loc[20, "close"] / stock.loc[15, "close"] - 1
    event = _valid_event()
    event["pre_5d_return"] = correct
    assert audit_event_rows(event, prices, source="synthetic").empty
    event.loc[0, "pre_5d_return"] = correct + 0.5
    assert "pre_5d_return" in set(audit_event_rows(event, prices, source="synthetic")["check"])


def _unresolved_row(**over) -> pd.DataFrame:
    base = {
        "source_purchase_id": 7, "ticker_normalized": "ABC",
        "filed_date": "2022-02-10", "traded_date": "2022-02-05",
        "label_excess_20d": np.nan, "excess_return_20d": np.nan,
        "price_target_available": 0, "missing_reason": "missing_price_history",
        "forward_return_20d": np.nan, "entry_close": np.nan, "exit_close": np.nan,
        "label_return_20d": np.nan, "benchmark_return_20d": np.nan,
        "benchmark_entry_close": np.nan, "benchmark_exit_close": np.nan,
    }
    base.update(over)
    return pd.DataFrame([base])


def test_unresolved_clean_row_passes():
    assert audit_unresolved_rows(_unresolved_row(), source="synthetic").empty


def test_unresolved_requires_documented_reason():
    assert "missing_reason_absent" in set(
        audit_unresolved_rows(_unresolved_row(missing_reason=None), source="synthetic")["check"])
    assert "unknown_missing_reason" in set(
        audit_unresolved_rows(_unresolved_row(missing_reason="banana"), source="synthetic")["check"])


def test_unresolved_fields_must_be_null():
    assert "unresolved_field_not_null" in set(
        audit_unresolved_rows(_unresolved_row(excess_return_20d=0.01), source="synthetic")["check"])
    assert "unresolved_field_not_null" in set(
        audit_unresolved_rows(_unresolved_row(forward_return_20d=0.02), source="synthetic")["check"])


def test_unresolved_negative_delay_reason_requires_inversion():
    # reason claims negative delay but filed precedes trade -> mismatch
    issues = audit_unresolved_rows(
        _unresolved_row(missing_reason="negative_disclosure_delay",
                        filed_date="2022-02-10", traded_date="2022-02-05"),
        source="synthetic")
    assert "missing_reason_mismatch" in set(issues["check"])


def _pit_frame() -> pd.DataFrame:
    # Two trades by the same politician (different source name formats) on ABC.
    return pd.DataFrame([
        {
            "name": "Roberts, Pat", "ticker_normalized": "ABC",
            "filed_date": "2022-02-01", "traded_date": "2022-01-25", "exit_date": "2022-03-01",
            "label_excess_20d": 1, "excess_return_20d": 0.05,
            "ticker_prior_trades_1y": 0,
            "politician_prior_known_trades_disclosure": 0, "politician_prior_known_trades_trade": 0,
            "politician_skill_score_disclosure": 0.5, "politician_skill_score_trade": 0.5,
        },
        {
            "name": "Hon. Pat Roberts", "ticker_normalized": "ABC",
            "filed_date": "2022-04-01", "traded_date": "2022-03-20", "exit_date": "2022-05-01",
            "label_excess_20d": 0, "excess_return_20d": -0.02,
            "ticker_prior_trades_1y": 1,
            "politician_prior_known_trades_disclosure": 1, "politician_prior_known_trades_trade": 1,
            "politician_skill_score_disclosure": 6.0 / 11.0, "politician_skill_score_trade": 6.0 / 11.0,
        },
    ])


def test_point_in_time_recompute_matches_correct_values():
    assert audit_point_in_time_features(_pit_frame(), source="combined").empty


def test_point_in_time_recompute_flags_wrong_politician_count():
    frame = _pit_frame()
    frame.loc[1, "politician_prior_known_trades_disclosure"] = 5  # true value is 1
    checks = set(audit_point_in_time_features(frame, source="combined")["check"])
    assert "politician_prior_known_trades_disclosure_recompute" in checks
    # ticker_prior_trades_1y is now verified exactly by audit_ticker_prior_exact.


def test_orphan_exclusion_targets_only_true_orphans():
    from congress_ptr.exclude_orphan_normalized_trades import (
        EXCLUDE_REASON,
        apply_exclusions,
        find_orphans,
    )

    conn = sqlite3.connect(":memory:")
    conn.executescript(
        """
        CREATE TABLE parsed_transactions (id INTEGER PRIMARY KEY);
        CREATE TABLE trades_normalized (
            id INTEGER PRIMARY KEY,
            parsed_transaction_id INTEGER,
            chamber TEXT,
            exclude_reason TEXT
        );
        INSERT INTO parsed_transactions VALUES (100);
        -- 1,2 orphaned (parents 232/233 absent); 3 has a valid parent;
        -- 4 orphaned but already excluded (must be left alone).
        INSERT INTO trades_normalized VALUES (1, 232, 'house', NULL);
        INSERT INTO trades_normalized VALUES (2, 233, 'house', NULL);
        INSERT INTO trades_normalized VALUES (3, 100, 'house', NULL);
        INSERT INTO trades_normalized VALUES (4, 999, 'senate', 'already_excluded');
        """
    )
    orphans = find_orphans(conn)
    assert {tid for tid, _, _ in orphans} == {1, 2}

    updated = apply_exclusions(conn, [tid for tid, _, _ in orphans])
    assert updated == 2
    # Valid-parent row and pre-excluded row are untouched; orphans now stamped.
    reasons = dict(conn.execute("SELECT id, exclude_reason FROM trades_normalized").fetchall())
    assert reasons == {1: EXCLUDE_REASON, 2: EXCLUDE_REASON, 3: None, 4: "already_excluded"}
    assert find_orphans(conn) == []  # nothing left to exclude


# --- exact ticker-prior recompute -------------------------------------------

def test_ticker_prior_exact_matches_and_flags_mismatch():
    universe = pd.DataFrame({
        "ticker_normalized": ["AAA", "AAA", "AAA", "BBB"],
        "filed_date": ["2022-01-01", "2022-06-01", "2022-12-01", "2022-05-01"],
    })
    # Both rows have the same window (expected 3). Row 0 stored correctly, row 1 wrong.
    modeled = pd.DataFrame({
        "ticker_normalized": ["AAA", "AAA"],
        "filed_date": ["2022-12-15", "2022-12-15"],
        "ticker_prior_trades_1y": [3, 2],
    })
    issues = audit_ticker_prior_exact(modeled, universe)
    assert list(issues["check"]) == ["ticker_prior_trades_1y_recompute"]
    assert int(issues.iloc[0]["expected"]) == 3 and int(issues.iloc[0]["actual"]) == 2


def test_ticker_prior_exact_excludes_same_day_and_out_of_window():
    universe = pd.DataFrame({
        "ticker_normalized": ["AAA", "AAA", "AAA"],
        # one exactly a year+ before (out), one same day (excluded), one inside
        "filed_date": ["2021-06-01", "2022-06-16", "2022-03-01"],
    })
    modeled = pd.DataFrame({
        "ticker_normalized": ["AAA"],
        "filed_date": ["2022-06-16"],
        "ticker_prior_trades_1y": [1],  # only the 2022-03-01 filing qualifies
    })
    assert audit_ticker_prior_exact(modeled, universe).empty


# --- exact co-trade recompute -----------------------------------------------

from ml_core.point_in_time import compute_co_trade_counts


def test_co_trade_public_known_strict_filing():
    uni = pd.DataFrame({
        "ticker_normalized": ["AAA", "AAA"],
        "traded_date": ["2022-03-01", "2022-03-03"],
        "filed_date": ["2022-03-20", "2022-03-10"],
        "name": ["Alice Adams", "Bob Brown"],
    })
    # X sees Y (Y filed 03-10 before X's 03-20); Y does NOT see X (X filed later).
    modeled = uni.assign(co_trade_count_5d_public_known=[1, 0])
    assert audit_co_trade_counts(modeled, uni).empty
    bad = modeled.copy()
    bad.loc[0, "co_trade_count_5d_public_known"] = 0
    assert "co_trade_count_5d_public_known_recompute" in set(
        audit_co_trade_counts(bad, uni)["check"])


def test_co_trade_same_day_filing_not_public_known():
    uni = pd.DataFrame({
        "ticker_normalized": ["AAA", "AAA"],
        "traded_date": ["2022-03-01", "2022-03-02"],
        "filed_date": ["2022-03-15", "2022-03-15"],  # same-day filing
        "name": ["X", "Y"],
    })
    modeled = uni.assign(co_trade_count_5d_public_known=[0, 0])
    assert audit_co_trade_counts(modeled, uni).empty  # strict other_filed < filed


def test_co_trade_unified_across_chamber_and_source_boundaries():
    # A House and a Senate trade near each other, and a historical and a live
    # trade near the 2023/2024 boundary, MUST see each other under the unified
    # definition (no per-chamber / per-source reset).
    uni = pd.DataFrame({
        "ticker_normalized": ["AAA", "AAA", "BBB", "BBB"],
        "traded_date": ["2022-03-01", "2022-03-02", "2023-12-28", "2023-12-29"],
        "filed_date": ["2022-03-20", "2022-03-05", "2024-01-10", "2023-12-30"],
        "name": ["Alice Adams", "Bob Brown", "Carol Clark", "Dan Davis"],
        "chamber": ["house", "senate", "house", "senate"],
    })
    expected = compute_co_trade_counts(uni, universe=uni)
    # House row sees the earlier-filed Senate trade; live row sees earlier-filed
    # historical trade across the 2023/2024 boundary.
    assert list(expected) == [1, 0, 1, 0]
    modeled = uni.assign(co_trade_count_5d_public_known=expected.to_numpy())
    assert audit_co_trade_counts(modeled, uni).empty


def test_co_trade_same_politician_across_name_formats_not_counted():
    # "Roberts, Pat" (historical format) and "Hon. Pat Roberts" (live format) are
    # ONE identity, so a co-trade by the same person is not an "other" co-trader.
    uni = pd.DataFrame({
        "ticker_normalized": ["AAA", "AAA"],
        "traded_date": ["2022-03-01", "2022-03-02"],
        "filed_date": ["2022-03-20", "2022-03-05"],
        "name": ["Roberts, Pat", "Hon. Pat Roberts"],
    })
    expected = compute_co_trade_counts(uni, universe=uni)
    assert list(expected) == [0, 0]  # same identity -> no cross-count


# --- missing_reason condition + precedence ----------------------------------

def _live_unresolved(**kw):
    row = {"label_excess_20d": None, "missing_reason": None, "security_id": 1,
           "ticker_normalized": "ABC", "filed_date": "2022-02-01", "traded_date": "2022-01-15"}
    row.update(kw)
    return row


def test_missing_reason_live_precedence_and_mismatch():
    prices = _prices()  # SPY + ABC
    rows = pd.DataFrame([
        _live_unresolved(security_id=None, missing_reason="missing_security_id"),
        _live_unresolved(ticker_normalized="NOPE", missing_reason="missing_price_history"),
        _live_unresolved(traded_date="2022-03-01", filed_date="2022-02-01",
                         missing_reason="negative_disclosure_delay"),
        # security_id null but WRONGLY blamed on price history -> precedence catches it
        _live_unresolved(security_id=None, missing_reason="missing_price_history"),
    ])
    issues = audit_missing_reason_precedence(rows, prices, source="live")
    assert list(issues["check"]) == ["missing_reason_condition"]
    assert issues.iloc[0]["expected"] == "missing_security_id"


def test_missing_reason_historical_before_history_and_unjustified():
    prices = _prices()
    spy = prices[prices["ticker_normalized"].eq("SPY")].reset_index(drop=True)
    valid_filed = spy.loc[20, "date"].date().isoformat()
    rows = pd.DataFrame([
        # filed before SPY history begins -> benchmark_history_starts_after_filing
        {"label_excess_20d": None, "missing_reason": "benchmark_history_starts_after_filing",
         "ticker_normalized": "ABC", "filed_date": "2021-06-01", "traded_date": "2021-05-01"},
        # fully reproducible row but flagged unresolved -> unjustified
        {"label_excess_20d": None, "missing_reason": "missing_price_history",
         "ticker_normalized": "ABC", "filed_date": valid_filed, "traded_date": valid_filed},
    ])
    issues = audit_missing_reason_precedence(rows, prices, source="historical")
    assert set(issues["check"]) == {"missing_reason_unjustified"}
