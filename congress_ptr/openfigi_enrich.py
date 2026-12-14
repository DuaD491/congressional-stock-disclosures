import argparse
import json
import logging
import os
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable, Optional

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from . import config, db
from .rate_limiter import RateLimiter

logger = logging.getLogger(__name__)

OPENFIGI_URL = "https://api.openfigi.com/v3/mapping"


@dataclass
class MappingResult:
    ticker_reported: str
    status: str
    figi: Optional[str] = None
    ticker_primary: Optional[str] = None
    name: Optional[str] = None
    market_sector: Optional[str] = None
    security_type: Optional[str] = None


def build_session(max_retries: int) -> requests.Session:
    retry = Retry(
        total=max_retries,
        read=max_retries,
        connect=max_retries,
        backoff_factor=0.5,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("POST",),
        raise_on_status=False,
        respect_retry_after_header=True,
    )
    adapter = HTTPAdapter(max_retries=retry)
    session = requests.Session()
    session.mount("https://", adapter)
    session.headers.update({
        "User-Agent": "congress-ptr-openfigi/0.1",
        "Content-Type": "application/json",
    })
    return session


def post_with_retries(
    session: requests.Session,
    payload: list[dict],
    *,
    max_retries: int,
    timeout: int,
) -> list[dict]:
    attempt = 0
    while True:
        attempt += 1
        try:
            response = session.post(OPENFIGI_URL, data=json.dumps(payload), timeout=timeout)
        except requests.RequestException as exc:
            if attempt >= max_retries:
                raise
            logger.warning("OpenFIGI request failed (%s). Retrying...", exc)
            time.sleep(min(2 ** attempt, 30))
            continue

        if response.status_code == 429:
            retry_after = response.headers.get("Retry-After")
            sleep_for = int(retry_after) if retry_after and retry_after.isdigit() else 5
            logger.warning("OpenFIGI rate limited (429). Sleeping %ss", sleep_for)
            time.sleep(sleep_for)
            if attempt >= max_retries:
                response.raise_for_status()
            continue

        if response.status_code >= 500 and attempt < max_retries:
            logger.warning("OpenFIGI server error %s. Retrying...", response.status_code)
            time.sleep(min(2 ** attempt, 30))
            continue

        response.raise_for_status()
        return response.json()


def normalize_ticker(ticker: str) -> str:
    return ticker.strip().upper()


def iter_distinct_tickers(conn: db.sqlite3.Connection) -> Iterable[str]:
    rows = conn.execute(
        """
        SELECT DISTINCT ticker
        FROM parsed_transactions
        WHERE ticker IS NOT NULL AND TRIM(ticker) != ''
        ORDER BY ticker;
        """
    ).fetchall()
    for row in rows:
        yield normalize_ticker(row["ticker"])


def get_existing_tickers(
    conn: db.sqlite3.Connection,
    *,
    exch_code: str,
    country_code: str,
) -> set[str]:
    rows = conn.execute(
        """
        SELECT ticker_reported
        FROM securities_figi_map
        WHERE exch_code = ? AND country_code = ?;
        """,
        (exch_code, country_code),
    ).fetchall()
    return {normalize_ticker(row["ticker_reported"]) for row in rows}


def build_jobs(tickers: list[str], exch_code: str) -> list[dict]:
    return [
        {
            "idType": "TICKER",
            "idValue": ticker,
            "exchCode": exch_code,
        }
        for ticker in tickers
    ]


def score_candidate(candidate: dict, *, exch_code: str) -> int:
    score = 0
    market_sec = candidate.get("marketSecDes") or candidate.get("marketSector")
    security_type = candidate.get("securityType") or ""
    if market_sec == "Equity":
        score += 2
    if "Common Stock" in security_type:
        score += 2
    if candidate.get("exchCode") == exch_code:
        score += 1
    return score


def pick_best_match(
    candidates: list[dict],
    *,
    exch_code: str,
) -> tuple[Optional[dict], str]:
    if not candidates:
        return None, "not_found"

    scored = [(score_candidate(c, exch_code=exch_code), c) for c in candidates]
    scored.sort(key=lambda item: item[0], reverse=True)
    best_score = scored[0][0]
    best = scored[0][1]
    best_count = sum(1 for score, _ in scored if score == best_score)
    status = "ambiguous" if best_count > 1 else "resolved"
    return best, status


def extract_mapping(ticker_reported: str, item: dict, *, exch_code: str) -> MappingResult:
    data = item.get("data") or []
    best, status = pick_best_match(data, exch_code=exch_code)
    if not best:
        return MappingResult(ticker_reported=ticker_reported, status="not_found")
    return MappingResult(
        ticker_reported=ticker_reported,
        status=status,
        figi=best.get("figi"),
        ticker_primary=best.get("ticker"),
        name=best.get("name"),
        market_sector=best.get("marketSector") or best.get("marketSecDes"),
        security_type=best.get("securityType"),
    )


def enrich_openfigi(
    *,
    db_path: Path,
    api_key: Optional[str],
    batch_size: int,
    requests_per_second: float,
    max_retries: int,
    timeout: int,
    exch_code: str,
    country_code: str,
) -> None:
    conn = db.get_connection(db_path)
    existing = get_existing_tickers(conn, exch_code=exch_code, country_code=country_code)

    tickers = [t for t in iter_distinct_tickers(conn) if t not in existing]
    if not tickers:
        logger.info("No new tickers to enrich.")
        return

    limiter = RateLimiter(requests_per_second)
    session = build_session(max_retries)
    if api_key:
        session.headers.update({"X-OPENFIGI-APIKEY": api_key})
    else:
        logger.info("No OpenFIGI API key found. Running without a key (lower limits).")

    now = datetime.utcnow().isoformat()
    for offset in range(0, len(tickers), batch_size):
        batch = tickers[offset: offset + batch_size]
        limiter.wait()
        payload = build_jobs(batch, exch_code)
        try:
            response_items = post_with_retries(
                session,
                payload,
                max_retries=max_retries,
                timeout=timeout,
            )
        except Exception as exc:  # noqa: BLE001
            logger.error("OpenFIGI request failed for batch starting at %s: %s", offset, exc)
            for ticker in batch:
                db.upsert_security_mapping(
                    conn,
                    ticker_reported=ticker,
                    exch_code=exch_code,
                    country_code=country_code,
                    status="not_found",
                    last_queried_at=now,
                )
            continue

        for ticker, item in zip(batch, response_items, strict=False):
            mapping = extract_mapping(ticker, item, exch_code=exch_code)
            db.upsert_security_mapping(
                conn,
                ticker_reported=mapping.ticker_reported,
                exch_code=exch_code,
                country_code=country_code,
                figi=mapping.figi,
                ticker_primary=mapping.ticker_primary,
                name=mapping.name,
                market_sector=mapping.market_sector,
                security_type=mapping.security_type,
                status=mapping.status,
                last_queried_at=now,
            )
        logger.info("Enriched %s/%s tickers", min(offset + batch_size, len(tickers)), len(tickers))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Backfill OpenFIGI mappings for PTR tickers")
    parser.add_argument("--db-path", type=Path, default=config.DEFAULT_DB_PATH)
    parser.add_argument("--batch-size", type=int, default=50)
    parser.add_argument("--rate", type=float, default=1.0, help="Requests per second")
    parser.add_argument("--max-retries", type=int, default=3)
    parser.add_argument("--timeout", type=int, default=15)
    parser.add_argument("--exch-code", type=str, default="US")
    parser.add_argument("--country-code", type=str, default="US")
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="OpenFIGI API key. Prefer the OPENFIGI_API_KEY environment variable.",
    )
    return parser


def main(argv: Optional[list[str]] = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    config.ensure_directories()

    api_key = args.api_key or os.getenv("OPENFIGI_API_KEY")
    if not api_key:
        raise SystemExit("Missing OPENFIGI_API_KEY (environment or --api-key).")

    enrich_openfigi(
        db_path=args.db_path,
        api_key=api_key,
        batch_size=max(1, args.batch_size),
        requests_per_second=max(args.rate, 0.1),
        max_retries=max(1, args.max_retries),
        timeout=max(1, args.timeout),
        exch_code=args.exch_code.strip().upper(),
        country_code=args.country_code.strip().upper(),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
