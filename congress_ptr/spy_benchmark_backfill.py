"""Safely backfill missing early SPY benchmark history into
``ml_baseline_prices_daily``.

Problem this fixes
------------------
SPY coverage in ``ml_baseline_prices_daily`` begins 2016-09-06, but the earliest
congressional filings are in January 2015. Events before the SPY start cannot
resolve a real benchmark entry/exit window (or the 120-session pre-event
momentum window), which produced 561 historical events with an invalid
SPY-excess label -- 530 of them a false 0% benchmark from reusing a single SPY
observation for both entry and exit.

What this command does
----------------------
Fetches SPY daily bars from Yahoo Finance with the SAME price convention as the
existing rows (``auto_adjust=False`` -> unadjusted ``Close``, ``source="yahoo"``)
and inserts ONLY the earlier missing dates. It never modifies existing rows.

Safety (fail-closed):
- Fetches an overlap window into the existing coverage and refuses to proceed
  unless every overlapping close matches the stored value within ``--tolerance``
  (guards against silently mixing an adjusted / different-provider series).
- Excludes any date already present (no duplicate ticker/date rows).
- Refuses to proceed if any candidate row has a missing or non-positive close.
- Default is a DRY RUN: candidate rows are written to a staging table and a
  report is printed; nothing touches ``ml_baseline_prices_daily`` until
  ``--apply`` is passed and validation has passed.

This command does NOT rebuild event tables or run experiments.
"""
from __future__ import annotations

import argparse
import sqlite3
from datetime import date, datetime, timedelta

from congress_ptr.prices import YahooFinanceProvider
from congress_ptr.spy_backfill_core import (
    PriceRow,
    coverage_report,
    decide_fail_closed,
    find_invalid_prices,
    is_idempotent_noop,
    partition_new_rows,
    validate_overlap,
)

ISO = "%Y-%m-%d"
DEFAULT_PRICE_TABLE = "ml_baseline_prices_daily"
DEFAULT_STAGING_TABLE = "ml_baseline_prices_daily_spy_backfill_staging"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--db-path", default="data/ptr.db")
    p.add_argument("--benchmark-ticker", default="SPY")
    p.add_argument("--start-date", default="2014-01-01",
                   help="Earliest date to backfill (>=120 sessions before the first 2015 filing).")
    p.add_argument("--end-date", default=None,
                   help="Latest fetch date. Default: existing SPY start + --overlap-days "
                        "(covers the gap and an overlap for validation).")
    p.add_argument("--overlap-days", type=int, default=180,
                   help="Calendar days past the existing SPY start to also fetch, for overlap validation.")
    p.add_argument("--tolerance", type=float, default=0.005,
                   help="Max allowed relative difference on overlapping closes (default 0.5%%).")
    p.add_argument("--price-table", default=DEFAULT_PRICE_TABLE)
    p.add_argument("--staging-table", default=DEFAULT_STAGING_TABLE)
    p.add_argument("--apply", action="store_true",
                   help="Insert validated new rows into the price table. Without it, dry-run to staging.")
    p.add_argument("--max-retries", type=int, default=3)
    p.add_argument("--timeout", type=int, default=45)
    return p


def _parse_date(s: str) -> date:
    return datetime.strptime(s, ISO).date()


def read_existing_spy(conn: sqlite3.Connection, price_table: str, ticker: str) -> dict[str, float | None]:
    rows = conn.execute(
        f"SELECT date, close FROM {price_table} WHERE ticker_normalized = ? ORDER BY date",
        (ticker,),
    ).fetchall()
    return {d: (float(c) if c is not None else None) for d, c in rows}


def fetch_spy_yahoo(ticker: str, start: date, end: date, *, timeout: int, max_retries: int) -> list[PriceRow]:
    """Fetch SPY from Yahoo with the unadjusted-Close convention (source='yahoo')."""
    provider = YahooFinanceProvider(timeout=timeout, max_retries=max_retries)
    bars = provider.fetch_prices_daily(ticker, start, end)
    return [
        PriceRow(date=b.date, open=b.open, high=b.high, low=b.low, close=b.close, volume=b.volume, source=b.source)
        for b in bars
        if b.source == "yahoo"  # never mix a non-yahoo bar into the yahoo series
    ]


def _write_staging(conn: sqlite3.Connection, staging_table: str, ticker: str, rows: list[PriceRow]) -> None:
    conn.execute(f"DROP TABLE IF EXISTS {staging_table}")
    conn.execute(
        f"""
        CREATE TABLE {staging_table} (
            ticker_normalized TEXT NOT NULL,
            date TEXT NOT NULL,
            open REAL, high REAL, low REAL, close REAL, volume INTEGER,
            source TEXT NOT NULL,
            UNIQUE(ticker_normalized, date)
        )
        """
    )
    conn.executemany(
        f"INSERT INTO {staging_table} (ticker_normalized, date, open, high, low, close, volume, source) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        [(ticker, r.date, r.open, r.high, r.low, r.close, r.volume, r.source) for r in rows],
    )
    conn.commit()


def _apply_rows(conn: sqlite3.Connection, price_table: str, ticker: str, rows: list[PriceRow]) -> int:
    """Insert new rows, never overwriting existing (ticker, date) pairs.

    ``rows`` are already guaranteed conflict-free by ``partition_new_rows``; the
    ``ON CONFLICT DO NOTHING`` is a belt-and-suspenders guard against a
    concurrent writer. Reported count is measured from the table, not the
    unreliable executemany rowcount.
    """
    before = conn.execute(
        f"SELECT COUNT(*) FROM {price_table} WHERE ticker_normalized = ?", (ticker,)
    ).fetchone()[0]
    conn.executemany(
        f"""
        INSERT INTO {price_table} (ticker_normalized, date, open, high, low, close, volume, source)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(ticker_normalized, date) DO NOTHING
        """,
        [(ticker, r.date, r.open, r.high, r.low, r.close, r.volume, r.source) for r in rows],
    )
    conn.commit()
    after = conn.execute(
        f"SELECT COUNT(*) FROM {price_table} WHERE ticker_normalized = ?", (ticker,)
    ).fetchone()[0]
    return after - before


def main() -> int:
    args = build_parser().parse_args()
    ticker = args.benchmark_ticker.upper()
    conn = sqlite3.connect(args.db_path, timeout=30)

    existing = read_existing_spy(conn, args.price_table, ticker)
    existing_dates = set(existing)
    existing_min = min(existing_dates) if existing_dates else None
    existing_max = max(existing_dates) if existing_dates else None

    start = _parse_date(args.start_date)
    if args.end_date:
        end = _parse_date(args.end_date)
    elif existing_min:
        end = _parse_date(existing_min) + timedelta(days=args.overlap_days)
    else:
        conn.close()
        raise SystemExit("No existing SPY rows and no --end-date given; refusing to guess a fetch window.")

    print("=== SPY benchmark backfill (dry-run)" if not args.apply else "=== SPY benchmark backfill (APPLY)", "===")
    print(f"db={args.db_path} price_table={args.price_table} ticker={ticker}")
    print(f"existing SPY coverage: {existing_min} .. {existing_max} ({len(existing_dates)} rows)")
    print(f"fetch window: {start.isoformat()} .. {end.isoformat()} (yahoo, auto_adjust=False -> unadjusted Close)")

    fetched = fetch_spy_yahoo(ticker, start, end, timeout=args.timeout, max_retries=args.max_retries)
    if not fetched:
        conn.close()
        print("ABORT: fetch returned no yahoo bars (network/provider issue). Nothing written.")
        return 2

    fetched_close = {r.date: r.close for r in fetched}
    overlap = validate_overlap(existing, fetched_close, tolerance=args.tolerance, require_overlap=bool(existing_dates))
    new_rows, duplicates = partition_new_rows(existing_dates, fetched)
    invalid_new = find_invalid_prices(new_rows)
    cov_new = coverage_report(new_rows)
    decision = decide_fail_closed(overlap, invalid_new, new_rows)

    print("\n--- overlap validation (convention check) ---")
    print(f"overlapping dates: {overlap.common_count} | max rel diff: {overlap.max_rel_diff:.6g} | "
          f"mean rel diff: {overlap.mean_rel_diff:.6g} | tolerance: {args.tolerance}")
    print(f"overlap ok: {overlap.ok} ({overlap.reason})")
    for d, e, f, rel in overlap.over_tolerance[:10]:
        print(f"  OVER  {d}: existing={e} fetched={f} rel={rel:.4g}")

    print("\n--- candidate rows ---")
    print(f"fetched bars: {len(fetched)} | new (to insert): {len(new_rows)} | duplicates skipped: {len(duplicates)}")
    print(f"new-row coverage: {cov_new['min_date']} .. {cov_new['max_date']} ({cov_new['count']} rows); "
          f"weekday gap upper bound: {cov_new['weekday_gap_upper_bound']}")
    print(f"invalid (missing/non-positive close) among new rows: {len(invalid_new)}")
    for r in invalid_new[:10]:
        print(f"  INVALID {r.date}: close={r.close}")

    print(f"\nfail-closed decision: proceed={decision.proceed}")
    for reason in decision.reasons:
        print(f"  - {reason}")

    if is_idempotent_noop(overlap, invalid_new, new_rows):
        conn.close()
        print("\nOK: SPY target already covered; nothing to insert (idempotent no-op).")
        return 0

    if not decision.proceed:
        conn.close()
        print("\nABORT: validation failed; no rows written to the price table.")
        return 2

    if not args.apply:
        _write_staging(conn, args.staging_table, ticker, new_rows)
        conn.close()
        print(f"\nDRY RUN: wrote {len(new_rows)} candidate rows to staging table '{args.staging_table}'.")
        print("Inspect them, then re-run with --apply to insert into the price table.")
        return 0

    inserted = _apply_rows(conn, args.price_table, ticker, new_rows)
    after = read_existing_spy(conn, args.price_table, ticker)
    conn.close()
    print(f"\nAPPLIED: inserted {inserted} new SPY rows into '{args.price_table}'.")
    print(f"SPY coverage now: {min(after)} .. {max(after)} ({len(after)} rows).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
