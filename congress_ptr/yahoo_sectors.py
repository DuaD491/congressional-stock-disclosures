import logging
import os
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional

import sqlite3

from .db import normalize_ticker_value

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class YahooSectorProfile:
    ticker: str
    sector: Optional[str]
    industry: Optional[str]
    quote_type: Optional[str]
    long_name: Optional[str]


def yahoo_symbol(ticker: str) -> Optional[str]:
    normalized = normalize_ticker_value(ticker)
    if not normalized:
        return None
    return normalized.replace(".", "-")


def fetch_yahoo_sector_profile(ticker: str) -> Optional[YahooSectorProfile]:
    symbol = yahoo_symbol(ticker)
    if not symbol:
        return None

    os.environ.setdefault("XDG_CACHE_HOME", "/tmp")

    import yfinance as yf

    try:
        info = yf.Ticker(symbol).get_info()
    except Exception as exc:  # noqa: BLE001
        logger.warning("Yahoo sector lookup failed for %s: %s", symbol, exc)
        return None

    if not isinstance(info, dict) or not info:
        return None

    return YahooSectorProfile(
        ticker=symbol,
        sector=_clean_text(info.get("sector")),
        industry=_clean_text(info.get("industry")),
        quote_type=_clean_text(info.get("quoteType")),
        long_name=_clean_text(info.get("longName") or info.get("shortName")),
    )


def _clean_text(value: object) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def iter_sector_targets(
    conn: sqlite3.Connection,
    *,
    only_missing: bool = True,
    limit: Optional[int] = None,
) -> list[sqlite3.Row]:
    clauses = [
        "COALESCE(ticker_primary, ticker_reported) IS NOT NULL",
        "TRIM(COALESCE(ticker_primary, ticker_reported)) != ''",
    ]
    if only_missing:
        clauses.append("sector_source IS NULL")
    sql = f"""
        SELECT id, ticker_primary, ticker_reported, name, yahoo_sector, yahoo_industry
        FROM securities
        WHERE {' AND '.join(clauses)}
        ORDER BY CASE WHEN ticker_primary IS NOT NULL THEN 0 ELSE 1 END, id
    """
    params: list[object] = []
    if limit is not None:
        sql += " LIMIT ?"
        params.append(limit)
    return conn.execute(sql, params).fetchall()


def update_security_sector(
    conn: sqlite3.Connection,
    *,
    security_id: int,
    profile: YahooSectorProfile,
    when: Optional[str] = None,
) -> None:
    when = when or datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    conn.execute(
        """
        UPDATE securities
        SET yahoo_sector=COALESCE(?, yahoo_sector),
            yahoo_industry=COALESCE(?, yahoo_industry),
            yahoo_quote_type=COALESCE(?, yahoo_quote_type),
            yahoo_long_name=COALESCE(?, yahoo_long_name),
            sector_source='yahoo',
            sector_updated_at=?
        WHERE id=?;
        """,
        (
            profile.sector,
            profile.industry,
            profile.quote_type,
            profile.long_name,
            when,
            security_id,
        ),
    )


def mark_security_sector_not_found(
    conn: sqlite3.Connection,
    *,
    security_id: int,
    when: Optional[str] = None,
) -> None:
    when = when or datetime.now(timezone.utc).replace(microsecond=0).isoformat()
    conn.execute(
        """
        UPDATE securities
        SET sector_source='yahoo_not_found',
            sector_updated_at=?
        WHERE id=?;
        """,
        (when, security_id),
    )


def backfill_yahoo_sectors(
    conn: sqlite3.Connection,
    *,
    limit: Optional[int] = None,
    only_missing: bool = True,
    sleep_seconds: float = 0.25,
) -> dict[str, int]:
    targets = iter_sector_targets(conn, only_missing=only_missing, limit=limit)
    stats = {"targets": len(targets), "updated": 0, "not_found": 0}
    for row in targets:
        ticker = row["ticker_primary"] or row["ticker_reported"]
        profile = fetch_yahoo_sector_profile(ticker)
        if profile is None or not any((profile.sector, profile.industry, profile.quote_type, profile.long_name)):
            mark_security_sector_not_found(conn, security_id=int(row["id"]))
            conn.commit()
            stats["not_found"] += 1
        else:
            update_security_sector(conn, security_id=int(row["id"]), profile=profile)
            conn.commit()
            stats["updated"] += 1
            logger.info(
                "Security %s %s: sector=%r industry=%r quote_type=%r",
                row["id"],
                ticker,
                profile.sector,
                profile.industry,
                profile.quote_type,
            )
        if sleep_seconds > 0:
            time.sleep(sleep_seconds)
    return stats
