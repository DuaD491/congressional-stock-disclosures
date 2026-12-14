import argparse
import csv
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path

from congress_ptr.prices import StooqProvider, YahooFinanceProvider


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Backfill prices for ml_baseline_purchases tickers")
    parser.add_argument("--db-path", default="data/ptr.db")
    parser.add_argument("--lookback-days", type=int, default=30)
    parser.add_argument("--lookahead-days", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=25)
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--timeout", type=int, default=30)
    parser.add_argument("--log-file", default=None)
    parser.add_argument("--overrides-csv", default="data/ml_ticker_overrides.csv")
    parser.add_argument(
        "--only-overrides",
        action="store_true",
        help="Only process tickers present in the overrides CSV",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Clear existing ML baseline price/coverage tables before backfilling",
    )
    parser.add_argument(
        "--retry-missing",
        action="store_true",
        help="Retry tickers currently marked missing instead of only processing unattempted tickers",
    )
    return parser


def load_ticker_overrides(path: Path) -> dict[str, tuple[str | None, bool, str]]:
    if not path.exists():
        return {}
    overrides: dict[str, tuple[str | None, bool, str]] = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            original = (row.get("ticker_original") or "").strip().upper()
            if not original:
                continue
            resolved = (row.get("ticker_resolved") or "").strip().upper() or None
            include_raw = (row.get("include_in_ml") or "1").strip().lower()
            include = include_raw not in {"0", "false", "no", "n"}
            resolution_type = (row.get("resolution_type") or "").strip()
            note = (row.get("note") or "").strip()
            if resolution_type:
                note = f"{resolution_type}: {note}" if note else resolution_type
            overrides[original] = (resolved, include, note)
    return overrides


def emit(payload: object, *, log_path: Path | None) -> None:
    line = f"{datetime.utcnow().isoformat()} {payload}"
    print(line, flush=True)
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")


def main() -> None:
    args = build_parser().parse_args()
    log_path = Path(args.log_file) if args.log_file else None
    ticker_overrides = load_ticker_overrides(Path(args.overrides_csv))

    price_table = "ml_baseline_prices_daily"
    coverage_table = "ml_baseline_price_coverage"

    conn = sqlite3.connect(args.db_path, timeout=30)
    conn.execute("PRAGMA journal_mode=WAL;")
    if args.reset:
        conn.execute(f"DROP TABLE IF EXISTS {price_table}")
        conn.execute(f"DROP TABLE IF EXISTS {coverage_table}")
        conn.commit()
    conn.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {price_table} (
            id INTEGER PRIMARY KEY,
            ticker_normalized TEXT NOT NULL,
            date TEXT NOT NULL,
            open REAL,
            high REAL,
            low REAL,
            close REAL,
            volume INTEGER,
            source TEXT NOT NULL,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(ticker_normalized, date)
        )
        """
    )
    conn.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {coverage_table} (
            ticker_normalized TEXT PRIMARY KEY,
            start_date TEXT NOT NULL,
            end_date TEXT NOT NULL,
            rows_written INTEGER NOT NULL DEFAULT 0,
            source TEXT,
            status TEXT NOT NULL,
            note TEXT,
            updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        )
        """
    )

    if args.retry_missing:
        rows = conn.execute(
            f"""
            SELECT p.ticker_normalized,
                   MIN(CASE WHEN p.traded_date < p.filed_date OR p.filed_date IS NULL THEN p.traded_date ELSE p.filed_date END) AS min_event_date,
                   MAX(CASE WHEN p.filed_date > p.traded_date OR p.traded_date IS NULL THEN p.filed_date ELSE p.traded_date END) AS max_event_date
            FROM ml_baseline_purchases p
            JOIN {coverage_table} c ON c.ticker_normalized = p.ticker_normalized
            WHERE p.ticker_normalized IS NOT NULL
              AND TRIM(p.ticker_normalized) != ''
              AND c.status = 'missing'
            GROUP BY p.ticker_normalized
            ORDER BY p.ticker_normalized
            """
        ).fetchall()
    else:
        rows = conn.execute(
            f"""
            SELECT p.ticker_normalized,
                   MIN(CASE WHEN p.traded_date < p.filed_date OR p.filed_date IS NULL THEN p.traded_date ELSE p.filed_date END) AS min_event_date,
                   MAX(CASE WHEN p.filed_date > p.traded_date OR p.traded_date IS NULL THEN p.filed_date ELSE p.traded_date END) AS max_event_date
            FROM ml_baseline_purchases p
            LEFT JOIN {coverage_table} c ON c.ticker_normalized = p.ticker_normalized
            WHERE p.ticker_normalized IS NOT NULL
              AND TRIM(p.ticker_normalized) != ''
              AND c.ticker_normalized IS NULL
            GROUP BY p.ticker_normalized
            ORDER BY p.ticker_normalized
            """
        ).fetchall()
    if args.only_overrides:
        rows = [row for row in rows if row[0] in ticker_overrides]

    stooq = StooqProvider(max_retries=args.max_retries, timeout=args.timeout)
    yahoo = YahooFinanceProvider(max_retries=2, timeout=args.timeout)

    insert_price_sql = f"""
    INSERT INTO {price_table} (ticker_normalized, date, open, high, low, close, volume, source)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    ON CONFLICT(ticker_normalized, date) DO UPDATE SET
        open=excluded.open,
        high=excluded.high,
        low=excluded.low,
        close=excluded.close,
        volume=excluded.volume,
        source=excluded.source
    """
    upsert_cov_sql = f"""
    INSERT INTO {coverage_table} (ticker_normalized, start_date, end_date, rows_written, source, status, note, updated_at)
    VALUES (?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
    ON CONFLICT(ticker_normalized) DO UPDATE SET
        start_date=excluded.start_date,
        end_date=excluded.end_date,
        rows_written=excluded.rows_written,
        source=excluded.source,
        status=excluded.status,
        note=excluded.note,
        updated_at=CURRENT_TIMESTAMP
    """

    success = 0
    failed = 0
    total = len(rows)
    emit(
        {
            "event": "start",
            "db_path": args.db_path,
            "retry_missing": args.retry_missing,
            "remaining_at_start": total,
        },
        log_path=log_path,
    )
    for idx, (ticker, min_date, max_date) in enumerate(rows, start=1):
        start_date = datetime.strptime(min_date, "%Y-%m-%d").date() - timedelta(days=args.lookback_days)
        end_date = datetime.strptime(max_date, "%Y-%m-%d").date() + timedelta(days=args.lookahead_days)

        resolved_ticker, include_in_ml, override_note = ticker_overrides.get(ticker, (ticker, True, ""))
        if not include_in_ml:
            failed += 1
            conn.execute(
                upsert_cov_sql,
                (ticker, start_date.isoformat(), end_date.isoformat(), 0, None, "dropped", override_note),
            )
            emit(
                {
                    "event": "ticker_dropped",
                    "ticker": ticker,
                    "note": override_note,
                },
                log_path=log_path,
            )
            continue

        fetch_ticker = resolved_ticker or ticker
        bars = stooq.fetch_prices_daily(fetch_ticker, start_date, end_date)
        if not bars:
            bars = yahoo.fetch_prices_daily(fetch_ticker, start_date, end_date)

        if not bars:
            failed += 1
            conn.execute(
                upsert_cov_sql,
                (ticker, start_date.isoformat(), end_date.isoformat(), 0, None, "missing", override_note or None),
            )
            emit(
                {
                    "event": "ticker_missing",
                    "ticker": ticker,
                    "fetch_ticker": fetch_ticker,
                    "start_date": start_date.isoformat(),
                    "end_date": end_date.isoformat(),
                },
                log_path=log_path,
            )
        else:
            conn.executemany(
                insert_price_sql,
                [
                    (ticker, bar.date, bar.open, bar.high, bar.low, bar.close, bar.volume, bar.source)
                    for bar in bars
                ],
            )
            conn.execute(
                upsert_cov_sql,
                (ticker, start_date.isoformat(), end_date.isoformat(), len(bars), bars[0].source, "ok", None),
            )
            success += 1
            emit(
                {
                    "event": "ticker_ok",
                    "ticker": ticker,
                    "fetch_ticker": fetch_ticker,
                    "rows_written": len(bars),
                    "source": bars[0].source,
                },
                log_path=log_path,
            )

        if idx % args.batch_size == 0:
            conn.commit()
            emit(
                {
                    "event": "progress",
                    "processed_this_run": idx,
                    "remaining_at_start": total,
                    "success_this_run": success,
                    "failed_this_run": failed,
                },
                log_path=log_path,
            )

    conn.commit()
    conn.execute(f"CREATE INDEX IF NOT EXISTS idx_{price_table}_ticker_date ON {price_table}(ticker_normalized, date)")
    conn.execute(f"CREATE INDEX IF NOT EXISTS idx_{price_table}_date ON {price_table}(date)")
    conn.commit()

    summary = conn.execute(f"SELECT COUNT(*) FROM {price_table}").fetchone()[0]
    covered = conn.execute(f"SELECT COUNT(*) FROM {coverage_table}").fetchone()[0]
    emit(
        {
            "event": "done",
            "completed_this_run": total,
            "success_this_run": success,
            "failed_this_run": failed,
            "coverage_rows_total": covered,
            "price_rows_total": summary,
        },
        log_path=log_path,
    )


if __name__ == "__main__":
    main()
