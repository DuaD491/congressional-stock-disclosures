import argparse
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

from . import config, db
from .openfigi_enrich import build_session, post_with_retries
from .rate_limiter import RateLimiter

logger = logging.getLogger(__name__)


def build_figi_jobs(figis: list[str]) -> list[dict]:
    return [{"idType": "ID_BB_GLOBAL", "idValue": figi} for figi in figis]


def extract_figi_mapping(item: dict) -> Optional[dict]:
    data = item.get("data") or []
    if not data:
        return None
    return data[0]


def iter_target_figis(conn: db.sqlite3.Connection, *, only_missing_prices: bool, limit: Optional[int]) -> list[tuple[int, str]]:
    where = "WHERE s.figi IS NOT NULL AND TRIM(s.figi) != ''"
    if only_missing_prices:
        where += " AND pd.id IS NULL"
    query = f"""
        SELECT s.id AS security_id, s.figi
        FROM securities s
        JOIN parsed_transactions pt ON pt.security_id = s.id
        LEFT JOIN prices_daily pd ON pd.security_id = s.id
        {where}
        GROUP BY s.id
        ORDER BY s.id
    """
    params: list = []
    if limit:
        query += " LIMIT ?"
        params.append(limit)
    rows = conn.execute(query, params).fetchall()
    return [(int(row["security_id"]), row["figi"]) for row in rows]


def refresh_tickers_from_figi(
    *,
    db_path: Path,
    api_key: str,
    batch_size: int,
    requests_per_second: float,
    max_retries: int,
    timeout: int,
    only_missing_prices: bool,
    limit: Optional[int],
) -> None:
    conn = db.get_connection(db_path)
    targets = iter_target_figis(conn, only_missing_prices=only_missing_prices, limit=limit)
    if not targets:
        logger.info("No FIGI targets found.")
        return

    limiter = RateLimiter(requests_per_second)
    session = build_session(max_retries)
    session.headers.update({"X-OPENFIGI-APIKEY": api_key})

    updated = 0
    for offset in range(0, len(targets), batch_size):
        batch = targets[offset: offset + batch_size]
        figis = [figi for _, figi in batch]
        limiter.wait()
        payload = build_figi_jobs(figis)
        try:
            response_items = post_with_retries(
                session,
                payload,
                max_retries=max_retries,
                timeout=timeout,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("OpenFIGI FIGI lookup failed at batch %s: %s", offset, exc)
            continue

        now = datetime.utcnow().isoformat()
        for (security_id, figi), item in zip(batch, response_items, strict=False):
            mapping = extract_figi_mapping(item)
            if not mapping:
                continue
            ticker = mapping.get("ticker")
            if not ticker:
                continue
            conn.execute(
                """
                UPDATE securities
                SET ticker_primary=COALESCE(?, ticker_primary),
                    name=COALESCE(?, name),
                    market_sector=COALESCE(?, market_sector),
                    security_type=COALESCE(?, security_type),
                    updated_at=COALESCE(?, updated_at)
                WHERE id=?;
                """,
                (
                    ticker,
                    mapping.get("name"),
                    mapping.get("marketSector") or mapping.get("marketSecDes"),
                    mapping.get("securityType"),
                    now,
                    security_id,
                ),
            )
            updated += 1
        conn.commit()

        logger.info("Processed %s/%s FIGI mappings", min(offset + batch_size, len(targets)), len(targets))

    logger.info("Updated %s securities from FIGI", updated)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Refresh ticker_primary from FIGI via OpenFIGI")
    parser.add_argument("--db-path", type=Path, default=config.DEFAULT_DB_PATH)
    parser.add_argument("--batch-size", type=int, default=50)
    parser.add_argument("--rate", type=float, default=1.0, help="Requests per second")
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--timeout", type=int, default=15)
    parser.add_argument("--api-key", type=str, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--all", action="store_true", help="Include securities that already have prices")
    return parser


def main(argv: Optional[list[str]] = None) -> None:
    logging.basicConfig(level=logging.INFO)
    load_dotenv(".env")
    parser = build_parser()
    args = parser.parse_args(argv)
    config.ensure_directories()

    api_key = args.api_key or os.getenv("OPENFIGI_API_KEY")
    if not api_key:
        raise SystemExit("Missing OPENFIGI_API_KEY (env or --api-key).")

    refresh_tickers_from_figi(
        db_path=args.db_path,
        api_key=api_key,
        batch_size=max(1, args.batch_size),
        requests_per_second=max(args.rate, 0.1),
        max_retries=max(1, args.max_retries),
        timeout=max(1, args.timeout),
        only_missing_prices=not args.all,
        limit=args.limit,
    )


if __name__ == "__main__":
    main()
