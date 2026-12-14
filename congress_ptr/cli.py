import argparse
import re
import logging
from datetime import date, datetime, timedelta
from pathlib import Path

from . import config, db
from .downloader import backoff_sleep, download_pdf
from .house.index_fetcher import download_house_index
from .house.index_ingest import ingest_house_index
from .parser import parse_pdf_transactions, parse_senate_pdf_transactions
from .logging_config import configure_logging
from .network import create_session
from .normalize import rebuild_normalized_trades
from .prices import ensure_prices, load_price_symbol_overrides
from .rate_limiter import RateLimiter
from .trade_price_events import rebuild_trade_price_events
from .yahoo_sectors import backfill_yahoo_sectors

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Ingest and download Congressional PTR PDFs")
    parser.add_argument("--db-path", type=Path, default=config.DEFAULT_DB_PATH)
    parser.add_argument(
        "--chamber", choices=sorted(config.SUPPORTED_CHAMBERS), default=config.CHAMBER_HOUSE,
        help="Chamber to target. Run House and Senate explicitly when rebuilding both.",
    )
    parser.add_argument("-v", "--verbose", action="count", default=2, help="Increase verbosity (repeatable)")

    sub = parser.add_subparsers(dest="command", required=True)

    fetch = sub.add_parser("fetch-index", help="Download the yearly index file")
    fetch.add_argument("--year", type=int, required=True)
    fetch.add_argument("--dest", type=Path, default=None, help="Destination directory for the index")
    fetch.add_argument("--index-url", type=str, default=None, help="Override the index URL")
    fetch.add_argument("--timeout", type=int, default=config.DEFAULT_TIMEOUT)
    fetch.add_argument("--overwrite", action="store_true")
    fetch.add_argument("--max-retries", type=int, default=config.DEFAULT_MAX_RETRIES)

    ingest = sub.add_parser("ingest-index", help="Ingest index rows into SQLite")
    ingest.add_argument("--year", type=int, required=True)
    ingest.add_argument("--index-file", type=Path, required=True)

    dl = sub.add_parser("download-pdfs", help="Download PTR PDFs for ingested filings")
    dl.add_argument("--year", type=int, required=False, help="Limit downloads to a given year")
    dl.add_argument("--force", action="store_true", help="Re-download even if file exists")
    dl.add_argument("--rate", type=float, default=config.DEFAULT_REQUESTS_PER_SECOND, help="Requests per second")
    dl.add_argument("--timeout", type=int, default=config.DEFAULT_TIMEOUT)
    dl.add_argument("--max-retries", type=int, default=config.DEFAULT_MAX_RETRIES)
    dl.add_argument(
        "--filing-type",
        default="P",
        help="House filing type code(s) to download (default P for PTR; use 'all' to skip filter; comma-separated for multiple)",
    )

    status = sub.add_parser("status", help="Show ingestion/download status counts")
    status.add_argument("--year", type=int, required=False)

    parse = sub.add_parser("parse-pdfs", help="Parse downloaded PDFs into structured data")
    parse.add_argument("--year", type=int, required=False, help="Limit to a given year")
    parse.add_argument("--max", type=int, default=None, help="Optional max files to parse")
    parse.add_argument(
        "--pdf-dir",
        type=Path,
        default=None,
        help="Optional directory of PDFs to parse (used for senate if DB has no rows)",
    )
    parse.add_argument(
        "--allow-empty-parse",
        action="store_true",
        help="Allow a zero-row parse to replace existing parsed rows for the filing",
    )

    classify = sub.add_parser("classify-assets", help="Classify parsed transactions (idempotent)")
    classify.add_argument("--year", type=int, required=False, help="Limit to a given year")

    normalize = sub.add_parser("normalize-trades", help="Build canonical normalized trades from parsed filings")
    normalize.add_argument("--year", type=int, required=False, help="Limit to a given year")

    price_events = sub.add_parser("build-price-events", help="Build price labels for normalized trades")
    price_events.add_argument("--year", type=int, required=False, help="Limit to a given year")
    price_events.add_argument("--holding-days", type=int, default=20, help="Trading sessions after disclosure")
    price_events.add_argument("--benchmark-ticker", default="SPY", help="Benchmark ticker for excess return")
    price_events.add_argument(
        "--entry-timing",
        choices=("same_close", "next_close"),
        default="same_close",
        help="next_close enters at the first close strictly after filed_date; "
        "always provide an explicit output table and view for a rebuild",
    )
    price_events.add_argument(
        "--output-table",
        default=None,
        help="Required safety override for a new event-table build",
    )
    price_events.add_argument(
        "--view-name",
        default=None,
        help="Override the ml_live_events view name (pair with --output-table)",
    )

    prices = sub.add_parser("backfill-prices", help="Backfill daily prices for securities")
    prices.add_argument("--year", type=int, required=False, help="Limit to transactions from a given year")
    prices.add_argument("--lookback-days", type=int, default=90, help="Days before transaction date to fetch")
    prices.add_argument("--lookahead-days", type=int, default=90, help="Days after transaction date to fetch")
    prices.add_argument("--recent-days", type=int, default=30, help="Refresh prices for recent transactions")
    prices.add_argument("--max-retries", type=int, default=config.DEFAULT_MAX_RETRIES)
    prices.add_argument("--timeout", type=int, default=45)
    prices.add_argument("--max-securities", type=int, default=None, help="Optional cap on securities to process")

    refresh = sub.add_parser(
        "refresh-ml-pipeline",
        help="Run the local parser/classifier/normalizer/price-label pipeline for ML training",
    )
    refresh.add_argument("--year", type=int, required=False, help="Limit to transactions from a given year")
    refresh.add_argument("--parse-pdfs", action="store_true", help="Reparse downloaded/local PDFs before rebuilding")
    refresh.add_argument("--max-pdfs", type=int, default=None, help="Optional cap when --parse-pdfs is used")
    refresh.add_argument("--pdf-dir", type=Path, default=None, help="Optional PDF directory, mainly for senate")
    refresh.add_argument(
        "--allow-empty-parse",
        action="store_true",
        help="Allow zero-row PDF parses to replace existing parsed rows",
    )
    refresh.add_argument("--skip-price-backfill", action="store_true", help="Use already cached prices only")
    refresh.add_argument("--lookback-days", type=int, default=90, help="Days before transaction date to fetch")
    refresh.add_argument("--lookahead-days", type=int, default=90, help="Days after transaction date to fetch")
    refresh.add_argument("--recent-days", type=int, default=30, help="Refresh prices for recent transactions")
    refresh.add_argument("--max-retries", type=int, default=config.DEFAULT_MAX_RETRIES)
    refresh.add_argument("--timeout", type=int, default=45)
    refresh.add_argument("--max-securities", type=int, default=None, help="Optional cap on securities to process")
    refresh.add_argument("--holding-days", type=int, default=20, help="Trading sessions after disclosure")
    refresh.add_argument("--benchmark-ticker", default="SPY", help="Benchmark ticker for excess return")

    retry_overrides = sub.add_parser("retry-price-overrides", help="Retry prices for securities listed in price_symbol_overrides.csv")
    retry_overrides.add_argument("--lookback-days", type=int, default=3650, help="Days back to fetch")
    retry_overrides.add_argument("--max-retries", type=int, default=config.DEFAULT_MAX_RETRIES)
    retry_overrides.add_argument("--timeout", type=int, default=45)

    sectors = sub.add_parser("backfill-yahoo-sectors", help="Backfill ticker sectors and industries from Yahoo Finance")
    sectors.add_argument("--limit", type=int, default=None, help="Optional cap on securities to process")
    sectors.add_argument("--all", action="store_true", help="Refresh securities that already have Yahoo sector data")
    sectors.add_argument("--sleep", type=float, default=0.25, help="Seconds to sleep between Yahoo requests")

    return parser


def handle_fetch_index(args: argparse.Namespace) -> None:
    dest = args.dest or (config.HOUSE_RAW_DIR / str(args.year))
    session = create_session(max_retries=args.max_retries)
    path = download_house_index(
        year=args.year,
        dest_dir=dest,
        session=session,
        timeout=args.timeout,
        index_url=args.index_url,
        overwrite=args.overwrite,
    )
    logger.info("Index saved at %s", path)


def handle_ingest_index(args: argparse.Namespace) -> None:
    ingest_house_index(index_file=args.index_file, year=args.year, db_path=args.db_path)


def handle_download_pdfs(args: argparse.Namespace) -> None:
    conn = db.get_connection(args.db_path)
    limiter = RateLimiter(args.rate)
    session = create_session(max_retries=args.max_retries)

    statuses = ("pending", "failed", "missing") if args.force else ("pending", "failed")
    categories = None
    if args.chamber == config.CHAMBER_HOUSE:
        filing_type = (args.filing_type or "").strip()
        if filing_type and filing_type.lower() != "all":
            categories = tuple(ft.strip() for ft in filing_type.split(",") if ft.strip()) or None
    rows = list(
        db.iter_filings(
            conn,
            chamber=args.chamber,
            year=args.year,
            statuses=statuses,
            categories=categories,
        )
    )
    logger.info("Found %s filings to download", len(rows))

    for row in rows:
        doc_id = row["doc_id"]
        year = row["year"]
        dest_dir = config.HOUSE_RAW_DIR / str(year)
        attempt = 0
        while True:
            attempt += 1
            result = download_pdf(
                doc_id=doc_id,
                year=year,
                dest_dir=dest_dir,
                session=session,
                timeout=args.timeout,
                rate_limiter=limiter,
                force=args.force,
            )
            now = datetime.utcnow().isoformat()
            if result.status == "failed" and attempt < args.max_retries:
                logger.info("Retrying %s (attempt %s)", doc_id, attempt + 1)
                backoff_sleep(attempt)
                continue

            db.update_download_status(
                conn,
                chamber=args.chamber,
                doc_id=doc_id,
                status=result.status,
                pdf_path=str(result.pdf_path) if result.pdf_path else None,
                sha256=result.sha256,
                error=result.error,
                downloaded_at=now if result.status == "downloaded" else None,
                last_attempted_at=now,
            )
            break


def handle_status(args: argparse.Namespace) -> None:
    conn = db.get_connection(args.db_path)
    counts = db.get_status_counts(conn, chamber=args.chamber, year=args.year)
    total = sum(counts.values())
    for status, count in counts.items():
        logger.info("%s: %s", status, count)
    logger.info("Total: %s", total)


def handle_parse_pdfs(args: argparse.Namespace) -> None:
    conn = db.get_connection(args.db_path)
    rows = list(
        db.iter_filings(
            conn,
            chamber=args.chamber,
            year=args.year,
            statuses=("downloaded",),
        )
    )
    if args.max:
        rows = rows[: args.max]
    logger.info("Parsing %s downloaded filings", len(rows))

    if rows:
        for row in rows:
            doc_id = row["doc_id"]
            year = row["year"]
            pdf_path = Path(row["pdf_path"]) if row["pdf_path"] else None
            if not pdf_path or not pdf_path.exists():
                logger.warning("PDF path missing for doc_id=%s", doc_id)
                continue
            if args.chamber == "senate":
                records = parse_senate_pdf_transactions(pdf_path)
                senator_name = db.derive_senator_name(doc_id)
                filing_date = db.derive_senate_filing_date(doc_id)
                if senator_name:
                    db.upsert_filing(
                        conn,
                        chamber="senate",
                        year=year,
                        doc_id=doc_id,
                        filer_name=senator_name,
                        filing_date=filing_date,
                        category=None,
                        source_index=None,
                    )
            else:
                records = parse_pdf_transactions(pdf_path)
            if _should_keep_existing_parse(conn, args, doc_id, records):
                continue
            db.replace_parsed_transactions(
                conn,
                chamber=args.chamber,
                year=year,
                doc_id=doc_id,
                records=records,
                filing_type=row["category"],
            )
            logger.info("Parsed %s transactions for doc_id=%s", len(records), doc_id)
        return

    if args.chamber != "senate":
        return

    pdf_dir = args.pdf_dir or Path("raw/senate/pdfs")
    pdf_paths = sorted(pdf_dir.glob("*.pdf"))
    if args.max:
        pdf_paths = pdf_paths[: args.max]
    logger.info("Parsing %s senate PDFs from %s", len(pdf_paths), pdf_dir)

    for pdf_path in pdf_paths:
        doc_id = pdf_path.stem
        year_match = re.search(r"senate_ptr_\d{2}-\d{2}-(\d{4})", pdf_path.name)
        year = int(year_match.group(1)) if year_match else (args.year or 0)
        records = parse_senate_pdf_transactions(pdf_path)
        senator_name = db.derive_senator_name(doc_id)
        filing_date = db.derive_senate_filing_date(doc_id)
        if senator_name:
            db.upsert_filing(
                conn,
                chamber="senate",
                year=year,
                doc_id=doc_id,
                filer_name=senator_name,
                filing_date=filing_date,
                category=None,
                source_index=None,
            )
        if _should_keep_existing_parse(conn, args, doc_id, records):
            continue
        db.replace_parsed_transactions(
            conn,
            chamber="senate",
            year=year,
            doc_id=doc_id,
            records=records,
        )
        logger.info("Parsed %s transactions for senate file=%s", len(records), pdf_path.name)


def _should_keep_existing_parse(
    conn,
    args: argparse.Namespace,
    doc_id: str,
    records: list[dict],
) -> bool:
    if records or getattr(args, "allow_empty_parse", False):
        return False
    existing = conn.execute(
        "SELECT COUNT(*) AS count FROM parsed_transactions WHERE chamber=? AND doc_id=?;",
        (args.chamber, doc_id),
    ).fetchone()["count"]
    if existing:
        logger.warning(
            "Parsed 0 transactions for doc_id=%s; keeping %s existing rows. "
            "Use --allow-empty-parse to overwrite.",
            doc_id,
            existing,
        )
        return True
    return False


def handle_classify_assets(args: argparse.Namespace) -> None:
    conn = db.get_connection(args.db_path)
    updated = db.classify_existing_transactions(conn, chamber=args.chamber, year=args.year)
    logger.info("Classified %s parsed transactions", updated)


def handle_normalize_trades(args: argparse.Namespace) -> None:
    conn = db.get_connection(args.db_path)
    rows = rebuild_normalized_trades(conn, chamber=args.chamber, year=args.year)
    logger.info("Normalized %s trades", rows)

    counts = conn.execute(
        """
        SELECT COALESCE(exclude_reason, 'included') AS bucket, COUNT(*) AS count
        FROM trades_normalized
        WHERE chamber = ?
          AND (? IS NULL OR parsed_transaction_id IN (
              SELECT id FROM parsed_transactions WHERE year = ?
          ))
        GROUP BY bucket
        ORDER BY count DESC;
        """,
        (args.chamber, args.year, args.year),
    ).fetchall()
    for row in counts:
        logger.info("%s: %s", row["bucket"], row["count"])


def handle_build_price_events(args: argparse.Namespace) -> None:
    conn = db.get_connection(args.db_path)
    db.sync_securities_from_figi_map(conn)
    linked = db.ensure_security_ids_for_transactions(conn)
    if linked:
        logger.info("Linked %s parsed transactions to securities", linked)
    entry_timing = getattr(args, "entry_timing", "same_close")
    variant = entry_timing != "same_close"
    default_table = "trade_price_events_nextclose" if variant else "trade_price_events"
    default_view = "ml_live_events_nextclose" if variant else "ml_live_events"
    counts = rebuild_trade_price_events(
        conn,
        chamber=args.chamber,
        year=args.year,
        holding_days=args.holding_days,
        benchmark_ticker=args.benchmark_ticker,
        entry_timing=entry_timing,
        output_table=getattr(args, "output_table", None) or default_table,
        view_name=getattr(args, "view_name", None) or default_view,
    )
    for key, value in counts.items():
        logger.info("%s: %s", key, value)


def _args_with(args: argparse.Namespace, **overrides: object) -> argparse.Namespace:
    data = vars(args).copy()
    data.update(overrides)
    return argparse.Namespace(**data)


def _parse_purchase_date(value: str) -> date | None:
    if not value:
        return None
    for fmt in ("%m/%d/%Y", "%m/%d/%y", "%Y-%m-%d"):
        try:
            return datetime.strptime(value, fmt).date()
        except ValueError:
            continue
    return None


def handle_backfill_prices(args: argparse.Namespace) -> None:
    conn = db.get_connection(args.db_path)
    db.sync_securities_from_figi_map(conn)
    db.ensure_security_ids_for_transactions(conn)

    clauses = [
        "security_id IS NOT NULL",
        "purchase_date IS NOT NULL",
        "TRIM(purchase_date) != ''",
    ]
    params: list[object] = []
    if getattr(args, "chamber", None):
        clauses.append("chamber = ?")
        params.append(args.chamber)
    if getattr(args, "year", None) is not None:
        clauses.append("year = ?")
        params.append(args.year)

    rows = conn.execute(
        f"""
        SELECT security_id, purchase_date
        FROM parsed_transactions
        WHERE {' AND '.join(clauses)};
        """,
        params,
    ).fetchall()

    bounds: dict[int, tuple[date, date]] = {}
    recent_set: set[int] = set()
    today = date.today()
    recent_cutoff = today - timedelta(days=max(args.recent_days, 1))

    for row in rows:
        parsed = _parse_purchase_date(row["purchase_date"])
        if not parsed:
            continue
        security_id = int(row["security_id"])
        current = bounds.get(security_id)
        if current is None:
            bounds[security_id] = (parsed, parsed)
        else:
            bounds[security_id] = (min(current[0], parsed), max(current[1], parsed))
        if parsed >= recent_cutoff:
            recent_set.add(security_id)

    security_ids = sorted(bounds.keys())
    if args.max_securities:
        security_ids = security_ids[: args.max_securities]

    logger.info("Backfilling prices for %s securities", len(security_ids))
    for security_id in security_ids:
        min_date, max_date = bounds[security_id]
        start_date = min_date - timedelta(days=max(args.lookback_days, 0))
        end_date = min(today, max_date + timedelta(days=max(args.lookahead_days, 0)))
        try:
            inserted = ensure_prices(
                conn,
                security_id=security_id,
                start_date=start_date,
                end_date=end_date,
                timeout=max(1, args.timeout),
                max_retries=max(1, args.max_retries),
            )
            logger.info(
                "Security %s: inserted/updated %s rows (%s -> %s)",
                security_id,
                inserted,
                start_date.isoformat(),
                end_date.isoformat(),
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Price backfill failed for security %s: %s", security_id, exc)

    if recent_set:
        logger.info("Refreshing recent prices for %s securities", len(recent_set))
    for security_id in sorted(recent_set):
        start_date = today - timedelta(days=max(args.recent_days, 1))
        try:
            ensure_prices(
                conn,
                security_id=security_id,
                start_date=start_date,
                end_date=today,
                timeout=max(1, args.timeout),
                max_retries=max(1, args.max_retries),
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Recent price refresh failed for security %s: %s", security_id, exc)


def handle_refresh_ml_pipeline(args: argparse.Namespace) -> None:
    if args.parse_pdfs:
        logger.info("Step 1/5: parsing PDFs")
        handle_parse_pdfs(_args_with(args, max=args.max_pdfs))
    else:
        logger.info("Step 1/5: skipping parse; using existing parsed transactions")

    logger.info("Step 2/5: classifying parsed assets")
    handle_classify_assets(args)

    logger.info("Step 3/5: rebuilding normalized trades")
    handle_normalize_trades(args)

    if args.skip_price_backfill:
        logger.info("Step 4/5: skipping price backfill; using cached prices")
    else:
        logger.info("Step 4/5: backfilling daily prices")
        handle_backfill_prices(args)

    logger.info("Step 5/5: rebuilding ML price events and live adapter view")
    handle_build_price_events(args)

    conn = db.get_connection(args.db_path)
    summary = conn.execute(
        """
        SELECT
            COUNT(*) AS rows,
            SUM(CASE WHEN label_excess_20d IS NOT NULL THEN 1 ELSE 0 END) AS labeled_rows,
            MIN(filed_date) AS min_filed_date,
            MAX(filed_date) AS max_filed_date
        FROM ml_live_events
        WHERE (? IS NULL OR chamber = ?);
        """,
        (getattr(args, "chamber", None), getattr(args, "chamber", None)),
    ).fetchone()
    logger.info(
        "ml_live_events rows=%s labeled_rows=%s filed_date=%s -> %s",
        summary["rows"],
        summary["labeled_rows"],
        summary["min_filed_date"],
        summary["max_filed_date"],
    )


def handle_retry_price_overrides(args: argparse.Namespace) -> None:
    conn = db.get_connection(args.db_path)
    overrides = load_price_symbol_overrides()
    security_ids = sorted({security_id for security_id, _provider in overrides.keys()})
    if not security_ids:
        logger.info("No price symbol overrides found at %s", config.PRICE_SYMBOL_OVERRIDES_PATH)
        return

    today = date.today()
    start_date = today - timedelta(days=max(args.lookback_days, 1))
    logger.info("Retrying prices for %s override securities", len(security_ids))
    for security_id in security_ids:
        try:
            inserted = ensure_prices(
                conn,
                security_id=security_id,
                start_date=start_date,
                end_date=today,
                timeout=max(1, args.timeout),
                max_retries=max(1, args.max_retries),
            )
            logger.info(
                "Security %s: inserted/updated %s rows (%s -> %s)",
                security_id,
                inserted,
                start_date.isoformat(),
                today.isoformat(),
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Override retry failed for security %s: %s", security_id, exc)


def handle_backfill_yahoo_sectors(args: argparse.Namespace) -> None:
    conn = db.get_connection(args.db_path)
    stats = backfill_yahoo_sectors(
        conn,
        limit=args.limit,
        only_missing=not args.all,
        sleep_seconds=max(args.sleep, 0.0),
    )
    logger.info(
        "Yahoo sector backfill targets=%s updated=%s not_found=%s",
        stats["targets"],
        stats["updated"],
        stats["not_found"],
    )


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    configure_logging(args.verbose)
    config.ensure_directories()

    if args.chamber not in config.SUPPORTED_CHAMBERS:
        parser.error(f"Unsupported chamber: {args.chamber}")

    match args.command:
        case "fetch-index":
            handle_fetch_index(args)
        case "ingest-index":
            handle_ingest_index(args)
        case "download-pdfs":
            handle_download_pdfs(args)
        case "status":
            handle_status(args)
        case "parse-pdfs":
            handle_parse_pdfs(args)
        case "classify-assets":
            handle_classify_assets(args)
        case "normalize-trades":
            handle_normalize_trades(args)
        case "build-price-events":
            handle_build_price_events(args)
        case "backfill-prices":
            handle_backfill_prices(args)
        case "refresh-ml-pipeline":
            handle_refresh_ml_pipeline(args)
        case "retry-price-overrides":
            handle_retry_price_overrides(args)
        case "backfill-yahoo-sectors":
            handle_backfill_yahoo_sectors(args)
        case _:
            parser.error("Unknown command")


if __name__ == "__main__":
    main()
