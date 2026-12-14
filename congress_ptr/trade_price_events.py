import logging
import sqlite3
from dataclasses import dataclass
from datetime import datetime
from typing import Optional

from . import db

logger = logging.getLogger(__name__)
MOMENTUM_WINDOWS = (5, 20, 60, 120)
MOMENTUM_SCORE_WEIGHTS = {
    5: 0.1,
    20: 0.4,
    60: 0.3,
    120: 0.2,
}


@dataclass(frozen=True)
class PriceSeries:
    dates: list[str]
    closes: list[float]


def initialize_trade_price_event_schema(
    conn: sqlite3.Connection, *, table: str = "trade_price_events"
) -> None:
    conn.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {table} (
            id INTEGER PRIMARY KEY,
            normalized_trade_id INTEGER NOT NULL UNIQUE,
            parsed_transaction_id INTEGER NOT NULL,
            security_id INTEGER,
            benchmark_security_id INTEGER,
            ticker_resolved TEXT,
            benchmark_ticker TEXT NOT NULL,
            chamber TEXT NOT NULL,
            name TEXT,
            state TEXT,
            district TEXT,
            filed_date TEXT,
            traded_date TEXT,
            reporting_delay_days INTEGER,
            trade_size_mid REAL,
            co_trade_count_5d_public_known INTEGER NOT NULL DEFAULT 0,
            excess_mom_5d REAL,
            excess_mom_20d REAL,
            excess_mom_60d REAL,
            excess_mom_120d REAL,
            momentum_score REAL,
            entry_date TEXT,
            entry_close REAL,
            exit_date TEXT,
            exit_close REAL,
            forward_return_20d REAL,
            pre_5d_return REAL,
            pre_20d_return REAL,
            benchmark_entry_date TEXT,
            benchmark_entry_close REAL,
            benchmark_exit_date TEXT,
            benchmark_exit_close REAL,
            benchmark_return_20d REAL,
            benchmark_pre_5d_return REAL,
            benchmark_pre_20d_return REAL,
            excess_return_20d REAL,
            label_return_20d INTEGER,
            label_excess_20d INTEGER,
            price_target_available INTEGER NOT NULL DEFAULT 0,
            benchmark_available INTEGER NOT NULL DEFAULT 0,
            missing_reason TEXT,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );
        """
    )
    conn.execute(
        f"CREATE INDEX IF NOT EXISTS idx_{table}_filed_date ON {table}(filed_date);"
    )
    conn.execute(
        f"CREATE INDEX IF NOT EXISTS idx_{table}_ticker ON {table}(ticker_resolved);"
    )
    conn.execute(
        f"CREATE INDEX IF NOT EXISTS idx_{table}_missing ON {table}(missing_reason);"
    )
    _ensure_column(conn, table, "co_trade_count_5d_public_known", "INTEGER NOT NULL DEFAULT 0")
    _ensure_column(conn, table, "excess_mom_5d", "REAL")
    _ensure_column(conn, table, "excess_mom_20d", "REAL")
    _ensure_column(conn, table, "excess_mom_60d", "REAL")
    _ensure_column(conn, table, "excess_mom_120d", "REAL")
    _ensure_column(conn, table, "momentum_score", "REAL")
    conn.execute(
        f"CREATE TRIGGER IF NOT EXISTS trg_{table}_updated_at AFTER UPDATE ON {table} "
        f"BEGIN UPDATE {table} SET updated_at = CURRENT_TIMESTAMP WHERE id = NEW.id; END;"
    )
    conn.commit()


def rebuild_trade_price_events(
    conn: sqlite3.Connection,
    *,
    chamber: Optional[str] = None,
    year: Optional[int] = None,
    holding_days: int = 20,
    benchmark_ticker: str = "SPY",
    entry_timing: str = "same_close",
    output_table: str = "trade_price_events",
    view_name: str = "ml_live_events",
) -> dict[str, int]:
    if entry_timing != "same_close" and output_table == "trade_price_events":
        raise ValueError(
            "refusing to overwrite the production trade_price_events table "
            "with an entry-timing variant: pass output_table/view_name "
            "(e.g. trade_price_events_nextclose / ml_live_events_nextclose)"
        )
    initialize_trade_price_event_schema(conn, table=output_table)
    _assert_no_orphan_normalized_trades(conn, chamber=chamber)

    benchmark_ticker = benchmark_ticker.upper()
    benchmark_security = db.get_security_by_ticker(conn, benchmark_ticker)
    benchmark_security_id = int(benchmark_security["id"]) if benchmark_security else None
    benchmark_series = _load_price_series(conn, benchmark_security_id) if benchmark_security_id else None

    clauses = ["tn.exclude_reason IS NULL"]
    params: list[object] = []
    if chamber:
        clauses.append("tn.chamber = ?")
        params.append(chamber)
    if year is not None:
        clauses.append("pt.year = ?")
        params.append(year)
    where = " AND ".join(clauses)

    rows = conn.execute(
        f"""
        SELECT
            tn.id AS normalized_trade_id,
            tn.parsed_transaction_id,
            pt.security_id,
            tn.ticker_resolved,
            tn.chamber,
            tn.name,
            tn.state,
            tn.district,
            tn.filed_date,
            tn.traded_date,
            tn.reporting_delay_days,
            tn.trade_size_mid
        FROM trades_normalized tn
        JOIN parsed_transactions pt ON pt.id = tn.parsed_transaction_id
        WHERE {where}
        ORDER BY tn.id;
        """,
        params,
    ).fetchall()
    co_trade_counts = _build_co_trade_counts(rows, window_days=5)

    series_cache: dict[int, Optional[PriceSeries]] = {}
    event_rows = []
    counts = {
        "rows": 0,
        "price_target_available": 0,
        "benchmark_available": 0,
        "missing_security_id": 0,
        "missing_price_history": 0,
        "missing_entry_price": 0,
        "missing_exit_price": 0,
        "missing_benchmark": 0,
    }
    for row in rows:
        event = _build_event_row(
            conn,
            row=row,
            series_cache=series_cache,
            benchmark_security_id=benchmark_security_id,
            benchmark_series=benchmark_series,
            holding_days=holding_days,
            benchmark_ticker=benchmark_ticker,
            co_trade_count_5d_public_known=co_trade_counts.get(int(row["normalized_trade_id"]), 0),
            entry_timing=entry_timing,
        )
        event_rows.append(event)
        counts["rows"] += 1
        if event["price_target_available"]:
            counts["price_target_available"] += 1
        if event["benchmark_available"]:
            counts["benchmark_available"] += 1
        missing_reason = event["missing_reason"]
        if missing_reason:
            counts[missing_reason] = counts.get(missing_reason, 0) + 1

    # Do not touch the existing destination until every replacement row has
    # been built and checked. A failed build therefore cannot erase the last
    # known table contents.
    for event in event_rows:
        _assert_complete_event_consistency(event)

    delete_clauses = []
    delete_params: list[object] = []
    if chamber:
        delete_clauses.append("chamber = ?")
        delete_params.append(chamber)
    if year is not None:
        delete_clauses.append(
            "parsed_transaction_id IN (SELECT id FROM parsed_transactions WHERE year = ?)"
        )
        delete_params.append(year)
    if delete_clauses:
        conn.execute(
            f"DELETE FROM {output_table} WHERE {' AND '.join(delete_clauses)};",
            delete_params,
        )
    else:
        conn.execute(f"DELETE FROM {output_table};")

    if event_rows:
        conn.executemany(
            f"""
            INSERT INTO {output_table} (
                normalized_trade_id, parsed_transaction_id, security_id, benchmark_security_id,
                ticker_resolved, benchmark_ticker, chamber, name, state, district, filed_date,
                traded_date, reporting_delay_days, trade_size_mid, co_trade_count_5d_public_known,
                excess_mom_5d, excess_mom_20d, excess_mom_60d, excess_mom_120d, momentum_score,
                entry_date, entry_close,
                exit_date, exit_close, forward_return_20d, pre_5d_return, pre_20d_return,
                benchmark_entry_date, benchmark_entry_close, benchmark_exit_date,
                benchmark_exit_close, benchmark_return_20d, benchmark_pre_5d_return,
                benchmark_pre_20d_return, excess_return_20d, label_return_20d,
                label_excess_20d, price_target_available, benchmark_available, missing_reason
            ) VALUES (
                :normalized_trade_id, :parsed_transaction_id, :security_id, :benchmark_security_id,
                :ticker_resolved, :benchmark_ticker, :chamber, :name, :state, :district, :filed_date,
                :traded_date, :reporting_delay_days, :trade_size_mid, :co_trade_count_5d_public_known,
                :excess_mom_5d, :excess_mom_20d, :excess_mom_60d, :excess_mom_120d, :momentum_score,
                :entry_date, :entry_close,
                :exit_date, :exit_close, :forward_return_20d, :pre_5d_return, :pre_20d_return,
                :benchmark_entry_date, :benchmark_entry_close, :benchmark_exit_date,
                :benchmark_exit_close, :benchmark_return_20d, :benchmark_pre_5d_return,
                :benchmark_pre_20d_return, :excess_return_20d, :label_return_20d,
                :label_excess_20d, :price_target_available, :benchmark_available, :missing_reason
            );
            """,
            event_rows,
        )
    conn.commit()
    refresh_ml_live_events_view(conn, view_name=view_name, source_table=output_table)
    return counts


def _assert_no_orphan_normalized_trades(
    conn: sqlite3.Connection, *, chamber: Optional[str] = None
) -> None:
    clauses = ["tn.exclude_reason IS NULL", "pt.id IS NULL"]
    params: list[object] = []
    if chamber:
        clauses.append("tn.chamber = ?")
        params.append(chamber)
    row = conn.execute(
        f"""
        SELECT COUNT(*)
        FROM trades_normalized tn
        LEFT JOIN parsed_transactions pt ON pt.id = tn.parsed_transaction_id
        WHERE {' AND '.join(clauses)}
        """,
        params,
    ).fetchone()
    count = int(row[0]) if row is not None else 0
    if count:
        scope = f" for chamber={chamber}" if chamber else ""
        raise ValueError(
            f"refusing event rebuild: {count} eligible normalized trades{scope} "
            "have no parsed_transaction parent"
        )


def refresh_ml_live_events_view(
    conn: sqlite3.Connection,
    *,
    view_name: str = "ml_live_events",
    source_table: str = "trade_price_events",
) -> None:
    conn.execute(f"DROP VIEW IF EXISTS {view_name};")
    conn.execute(
        f"""
        CREATE VIEW {view_name} AS
        SELECT
            normalized_trade_id AS source_purchase_id,
            ticker_resolved AS ticker,
            ticker_resolved AS ticker_normalized,
            NULL AS ticker_type,
            NULL AS company,
            name,
            NULL AS party,
            district,
            chamber,
            state,
            NULL AS trade_size_usd,
            NULL AS trade_size_low_usd,
            NULL AS trade_size_high_usd,
            trade_size_mid AS trade_size_mid_usd,
            NULL AS subholding,
            NULL AS description,
            NULL AS comments,
            traded_date,
            filed_date,
            reporting_delay_days AS disclosure_delay_days,
            co_trade_count_5d_public_known,
            excess_mom_5d,
            excess_mom_20d,
            excess_mom_60d,
            excess_mom_120d,
            momentum_score,
            entry_date,
            entry_close,
            exit_date,
            exit_close,
            forward_return_20d,
            pre_5d_return,
            pre_20d_return,
            benchmark_ticker,
            benchmark_entry_date,
            benchmark_entry_close,
            benchmark_exit_date,
            benchmark_exit_close,
            benchmark_return_20d,
            benchmark_pre_5d_return,
            benchmark_pre_20d_return,
            excess_return_20d,
            label_return_20d,
            label_excess_20d,
            NULL AS source_excess_return,
            NULL AS label_source_excess,
            price_target_available,
            ticker_prior_trades,
            ticker_prior_trades_1y,
            name_prior_trades,
            name_ticker_prior_trades,
            ticker_prior_events,
            ticker_prior_events_1y,
            name_prior_events,
            name_ticker_prior_events,
            0 AS politician_prior_known_trades_disclosure,
            0 AS politician_prior_known_count_disclosure,
            NULL AS politician_prior_win_rate_disclosure,
            NULL AS politician_prior_mean_excess_return_disclosure,
            0.5 AS politician_skill_score_disclosure,
            0 AS politician_prior_known_trades_trade,
            0 AS politician_prior_known_count_trade,
            NULL AS politician_prior_win_rate_trade,
            NULL AS politician_prior_mean_excess_return_trade,
            0.5 AS politician_skill_score_trade,
            normalized_trade_id,
            parsed_transaction_id,
            security_id,
            benchmark_security_id,
            missing_reason
        FROM (
            SELECT
                tpe.*,
                COUNT(*) OVER (
                    PARTITION BY ticker_resolved
                    ORDER BY filed_date, normalized_trade_id
                    ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
                ) AS ticker_prior_trades,
                (
                    SELECT COUNT(*)
                    FROM {source_table} prior
                    WHERE prior.ticker_resolved = tpe.ticker_resolved
                      AND prior.filed_date >= date(tpe.filed_date, '-365 days')
                      AND prior.filed_date < tpe.filed_date
                ) AS ticker_prior_trades_1y,
                COUNT(*) OVER (
                    PARTITION BY name
                    ORDER BY filed_date, normalized_trade_id
                    ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
                ) AS name_prior_trades,
                COUNT(*) OVER (
                    PARTITION BY name, ticker_resolved
                    ORDER BY filed_date, normalized_trade_id
                    ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
                ) AS name_ticker_prior_trades,
                COUNT(*) OVER (
                    PARTITION BY ticker_resolved
                    ORDER BY filed_date, normalized_trade_id
                    ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
                ) AS ticker_prior_events,
                (
                    SELECT COUNT(*)
                    FROM {source_table} prior
                    WHERE prior.ticker_resolved = tpe.ticker_resolved
                      AND prior.filed_date >= date(tpe.filed_date, '-365 days')
                      AND prior.filed_date < tpe.filed_date
                ) AS ticker_prior_events_1y,
                COUNT(*) OVER (
                    PARTITION BY name
                    ORDER BY filed_date, normalized_trade_id
                    ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
                ) AS name_prior_events,
                COUNT(*) OVER (
                    PARTITION BY name, ticker_resolved
                    ORDER BY filed_date, normalized_trade_id
                    ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
                ) AS name_ticker_prior_events
            FROM {source_table} tpe
        );
        """
    )
    conn.commit()


def _build_event_row(
    conn: sqlite3.Connection,
    *,
    row: sqlite3.Row,
    series_cache: dict[int, Optional[PriceSeries]],
    benchmark_security_id: Optional[int],
    benchmark_series: Optional[PriceSeries],
    holding_days: int,
    benchmark_ticker: str,
    co_trade_count_5d_public_known: int,
    entry_timing: str = "same_close",
) -> dict:
    base = {
        "normalized_trade_id": row["normalized_trade_id"],
        "parsed_transaction_id": row["parsed_transaction_id"],
        "security_id": row["security_id"],
        "benchmark_security_id": benchmark_security_id,
        "ticker_resolved": row["ticker_resolved"],
        "benchmark_ticker": benchmark_ticker,
        "chamber": row["chamber"],
        "name": row["name"],
        "state": row["state"],
        "district": row["district"],
        "filed_date": row["filed_date"],
        "traded_date": row["traded_date"],
        "reporting_delay_days": row["reporting_delay_days"],
        "trade_size_mid": row["trade_size_mid"],
        "co_trade_count_5d_public_known": co_trade_count_5d_public_known,
        "excess_mom_5d": None,
        "excess_mom_20d": None,
        "excess_mom_60d": None,
        "excess_mom_120d": None,
        "momentum_score": None,
        "entry_date": None,
        "entry_close": None,
        "exit_date": None,
        "exit_close": None,
        "forward_return_20d": None,
        "pre_5d_return": None,
        "pre_20d_return": None,
        "benchmark_entry_date": None,
        "benchmark_entry_close": None,
        "benchmark_exit_date": None,
        "benchmark_exit_close": None,
        "benchmark_return_20d": None,
        "benchmark_pre_5d_return": None,
        "benchmark_pre_20d_return": None,
        "excess_return_20d": None,
        "label_return_20d": None,
        "label_excess_20d": None,
        "price_target_available": 0,
        "benchmark_available": 0,
        "missing_reason": None,
    }

    security_id = row["security_id"]
    if security_id is None:
        base["missing_reason"] = "missing_security_id"
        return base

    security_id = int(security_id)
    series = series_cache.get(security_id)
    if security_id not in series_cache:
        series = _load_price_series(conn, security_id)
        series_cache[security_id] = series
    if not series:
        base["missing_reason"] = "missing_price_history"
        return base

    filed_date = _parse_iso_date(row["filed_date"])
    if filed_date is None:
        base["missing_reason"] = "missing_entry_price"
        return base
    if row["reporting_delay_days"] is not None and int(row["reporting_delay_days"]) < 0:
        base["missing_reason"] = "negative_disclosure_delay"
        return base

    if benchmark_series is None:
        base["missing_reason"] = "missing_benchmark"
        return base
    if filed_date < benchmark_series.dates[0]:
        base["missing_reason"] = "benchmark_history_starts_after_filing"
        return base
    benchmark_entry_idx = _entry_index(benchmark_series, filed_date, entry_timing)
    if benchmark_entry_idx is None:
        base["missing_reason"] = "missing_benchmark"
        return base
    benchmark_exit_idx = benchmark_entry_idx + holding_days
    if benchmark_exit_idx >= len(benchmark_series.dates):
        base["missing_reason"] = "missing_benchmark"
        return base

    entry_date = benchmark_series.dates[benchmark_entry_idx]
    exit_date = benchmark_series.dates[benchmark_exit_idx]
    entry_idx = _exact_index(series, entry_date)
    if entry_idx is None:
        base["missing_reason"] = "missing_exact_entry_session"
        return base
    exit_idx = _exact_index(series, exit_date)
    if exit_idx is None:
        base["missing_reason"] = "missing_exact_exit_session"
        return base

    forward_return = _compute_return(series, entry_idx, exit_idx)
    base["entry_date"] = series.dates[entry_idx]
    base["entry_close"] = series.closes[entry_idx]
    base["exit_date"] = series.dates[exit_idx]
    base["exit_close"] = series.closes[exit_idx]
    base["forward_return_20d"] = forward_return
    base["pre_5d_return"] = _compute_return(series, entry_idx - 5, entry_idx) if entry_idx >= 5 else None
    base["pre_20d_return"] = _compute_return(series, entry_idx - 20, entry_idx) if entry_idx >= 20 else None
    base["label_return_20d"] = int(forward_return > 0.0) if forward_return is not None else None
    base["price_target_available"] = 1 if forward_return is not None else 0

    benchmark = {
        "benchmark_entry_date": entry_date,
        "benchmark_entry_close": benchmark_series.closes[benchmark_entry_idx],
        "benchmark_exit_date": exit_date,
        "benchmark_exit_close": benchmark_series.closes[benchmark_exit_idx],
        "benchmark_return_20d": _compute_return(
            benchmark_series, benchmark_entry_idx, benchmark_exit_idx
        ),
        "benchmark_pre_5d_return": (
            _compute_return(benchmark_series, benchmark_entry_idx - 5, benchmark_entry_idx)
            if benchmark_entry_idx >= 5 else None
        ),
        "benchmark_pre_20d_return": (
            _compute_return(benchmark_series, benchmark_entry_idx - 20, benchmark_entry_idx)
            if benchmark_entry_idx >= 20 else None
        ),
    }
    base.update(benchmark)
    base.update(_momentum_features(series, benchmark_series, entry_idx, base["entry_date"]))
    if benchmark["benchmark_return_20d"] is not None:
        base["benchmark_available"] = 1
        if forward_return is not None:
            excess_return = forward_return - benchmark["benchmark_return_20d"]
            base["excess_return_20d"] = excess_return
            base["label_excess_20d"] = int(excess_return > 0.0)
    else:
        base["missing_reason"] = "missing_benchmark"

    return base


def _momentum_features(
    series: PriceSeries,
    benchmark_series: Optional[PriceSeries],
    entry_idx: int,
    entry_date: Optional[str],
) -> dict[str, Optional[float]]:
    out: dict[str, Optional[float]] = {}
    benchmark_entry_idx = _first_on_or_after(benchmark_series, entry_date) if benchmark_series and entry_date else None
    for window in MOMENTUM_WINDOWS:
        stock_mom = _compute_return(series, entry_idx - window, entry_idx) if entry_idx >= window else None
        benchmark_mom = (
            _compute_return(benchmark_series, benchmark_entry_idx - window, benchmark_entry_idx)
            if benchmark_series is not None and benchmark_entry_idx is not None and benchmark_entry_idx >= window
            else None
        )
        out[f"excess_mom_{window}d"] = (
            stock_mom - benchmark_mom if stock_mom is not None and benchmark_mom is not None else None
        )

    if all(out[f"excess_mom_{window}d"] is not None for window in MOMENTUM_WINDOWS):
        out["momentum_score"] = sum(
            MOMENTUM_SCORE_WEIGHTS[window] * out[f"excess_mom_{window}d"]
            for window in MOMENTUM_WINDOWS
        )
    else:
        out["momentum_score"] = None
    return out


def _build_co_trade_counts(rows: list[sqlite3.Row], *, window_days: int) -> dict[int, int]:
    by_ticker: dict[str, list[tuple[int, str, str, Optional[str]]]] = {}
    for row in rows:
        ticker = row["ticker_resolved"]
        traded_date = _parse_iso_date(row["traded_date"])
        filed_date = _parse_iso_date(row["filed_date"])
        name = (row["name"] or "").strip()
        if not ticker or not traded_date or not name:
            continue
        by_ticker.setdefault(ticker, []).append((int(row["normalized_trade_id"]), traded_date, name, filed_date))

    counts: dict[int, int] = {}
    for ticker_rows in by_ticker.values():
        ordered = sorted(ticker_rows, key=lambda item: item[1])
        for normalized_trade_id, traded_date, name, filed_date in ordered:
            traded_day = _date_ordinal(traded_date)
            public_known_other_names = {
                other_name
                for other_id, other_date, other_name, other_filed_date in ordered
                if filed_date is not None
                and other_filed_date is not None
                and other_id != normalized_trade_id
                and other_name != name
                and abs(_date_ordinal(other_date) - traded_day) <= window_days
                and other_filed_date < filed_date
            }
            counts[normalized_trade_id] = len(public_known_other_names)
    return counts


def _load_price_series(conn: sqlite3.Connection, security_id: Optional[int]) -> Optional[PriceSeries]:
    if security_id is None:
        return None
    rows = conn.execute(
        """
        SELECT date, close
        FROM prices_daily
        WHERE security_id = ?
          AND close IS NOT NULL
        ORDER BY date;
        """,
        (security_id,),
    ).fetchall()
    if not rows:
        return None
    return PriceSeries(
        dates=[row["date"] for row in rows],
        closes=[float(row["close"]) for row in rows],
    )


def _first_on_or_after(series: PriceSeries, day: str) -> Optional[int]:
    low = 0
    high = len(series.dates)
    while low < high:
        mid = (low + high) // 2
        if series.dates[mid] < day:
            low = mid + 1
        else:
            high = mid
    return low if low < len(series.dates) else None


def _exact_index(series: PriceSeries, day: str) -> Optional[int]:
    idx = _first_on_or_after(series, day)
    if idx is None or series.dates[idx] != day:
        return None
    return idx


def _entry_index(series: PriceSeries, day: str, entry_timing: str = "same_close") -> Optional[int]:
    """Entry session index under the timing convention.

    ``same_close``: first session on/after the filing date (default).
    ``next_close``: first session STRICTLY after it — conservative, since a
    filing published after hours is not tradable at that day's close. A
    weekend/holiday filing maps to the same next session under both rules.
    """
    idx = _first_on_or_after(series, day)
    if idx is None or entry_timing == "same_close":
        return idx
    if series.dates[idx] == day:
        idx += 1
    return idx if idx < len(series.dates) else None


def _compute_return(series: PriceSeries, start_idx: int, end_idx: int) -> Optional[float]:
    if start_idx < 0 or end_idx < 0 or start_idx >= len(series.closes) or end_idx >= len(series.closes):
        return None
    start = series.closes[start_idx]
    end = series.closes[end_idx]
    if start == 0:
        return None
    return end / start - 1.0


def _assert_complete_event_consistency(event: dict) -> None:
    """Fail before publication when a supposedly complete row is inconsistent."""
    if event.get("label_excess_20d") is None:
        if event.get("price_target_available") and not event.get("missing_reason"):
            raise ValueError("unlabeled event claims price_target_available without missing_reason")
        return
    if event.get("missing_reason") is not None:
        raise ValueError("labeled event carries a missing_reason")
    if event.get("entry_date") != event.get("benchmark_entry_date"):
        raise ValueError("stock and benchmark entry sessions differ")
    if event.get("exit_date") != event.get("benchmark_exit_date"):
        raise ValueError("stock and benchmark exit sessions differ")
    expected_stock = event["exit_close"] / event["entry_close"] - 1.0
    expected_spy = event["benchmark_exit_close"] / event["benchmark_entry_close"] - 1.0
    expected_excess = expected_stock - expected_spy
    checks = {
        "forward_return_20d": expected_stock,
        "benchmark_return_20d": expected_spy,
        "excess_return_20d": expected_excess,
    }
    for column, expected in checks.items():
        actual = event.get(column)
        if actual is None or abs(float(actual) - float(expected)) > 1e-9:
            raise ValueError(f"{column} is inconsistent with stored closes")
    if event.get("label_return_20d") != int(expected_stock > 0):
        raise ValueError("label_return_20d is inconsistent with return")
    if event.get("label_excess_20d") != int(expected_excess > 0):
        raise ValueError("label_excess_20d is inconsistent with excess return")


def _benchmark_returns(
    benchmark_series: Optional[PriceSeries],
    entry_date: Optional[str],
    exit_date: Optional[str],
) -> dict[str, Optional[float] | Optional[str]]:
    out = {
        "benchmark_entry_date": None,
        "benchmark_entry_close": None,
        "benchmark_exit_date": None,
        "benchmark_exit_close": None,
        "benchmark_return_20d": None,
        "benchmark_pre_5d_return": None,
        "benchmark_pre_20d_return": None,
    }
    if benchmark_series is None or entry_date is None or exit_date is None:
        return out

    entry_idx = _first_on_or_after(benchmark_series, entry_date)
    exit_idx = _first_on_or_after(benchmark_series, exit_date)
    if entry_idx is None or exit_idx is None:
        return out

    out["benchmark_entry_date"] = benchmark_series.dates[entry_idx]
    out["benchmark_entry_close"] = benchmark_series.closes[entry_idx]
    out["benchmark_exit_date"] = benchmark_series.dates[exit_idx]
    out["benchmark_exit_close"] = benchmark_series.closes[exit_idx]
    out["benchmark_return_20d"] = _compute_return(benchmark_series, entry_idx, exit_idx)
    out["benchmark_pre_5d_return"] = (
        _compute_return(benchmark_series, entry_idx - 5, entry_idx) if entry_idx >= 5 else None
    )
    out["benchmark_pre_20d_return"] = (
        _compute_return(benchmark_series, entry_idx - 20, entry_idx) if entry_idx >= 20 else None
    )
    return out


def _parse_iso_date(value: Optional[str]) -> Optional[str]:
    if not value:
        return None
    try:
        return datetime.strptime(value, "%Y-%m-%d").date().isoformat()
    except ValueError:
        return None


def _date_ordinal(value: str) -> int:
    return datetime.strptime(value, "%Y-%m-%d").date().toordinal()


def _ensure_column(conn: sqlite3.Connection, table: str, column: str, decl: str) -> None:
    cols = [row[1] for row in conn.execute(f"PRAGMA table_info({table});").fetchall()]
    if column not in cols:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {decl};")
