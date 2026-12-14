import logging
import sqlite3
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Iterable, Optional

import csv
import io
import requests

from . import config, db
from .network import create_session

logger = logging.getLogger(__name__)

DEFAULT_SOURCE = "price"


@dataclass(frozen=True)
class DailyBar:
    date: str
    open: Optional[float]
    high: Optional[float]
    low: Optional[float]
    close: Optional[float]
    volume: Optional[int]
    source: str = DEFAULT_SOURCE


@dataclass(frozen=True)
class PriceSymbolOverride:
    security_id: int
    provider: str
    symbol: str
    note: str = ""


class StooqProvider:
    def __init__(
        self,
        *,
        max_retries: int = 3,
        timeout: int = 45,
    ) -> None:
        self.max_retries = max(1, max_retries)
        self.timeout = max(1, timeout)
        self.session = create_session(max_retries=max_retries)

    def fetch_prices_daily(
        self,
        symbol: str,
        start_date: date,
        end_date: date,
    ) -> list[DailyBar]:
        stooq_symbol = _to_stooq_symbol(symbol)
        url = f"https://stooq.com/q/d/l/?s={stooq_symbol}&i=d"
        data = self._get_with_retries(url)
        if not data:
            return []
        reader = csv.DictReader(io.StringIO(data))
        bars: list[DailyBar] = []
        for row in reader:
            date_str = row.get("Date")
            if not date_str:
                continue
            try:
                day = datetime.strptime(date_str, "%Y-%m-%d").date()
            except ValueError:
                continue
            if day < start_date or day > end_date:
                continue
            bars.append(
                DailyBar(
                    date=date_str,
                    open=_parse_float(row.get("Open")),
                    high=_parse_float(row.get("High")),
                    low=_parse_float(row.get("Low")),
                    close=_parse_float(row.get("Close")),
                    volume=_parse_int(row.get("Volume")),
                    source="stooq",
                )
            )
        bars.sort(key=lambda b: b.date)
        return bars

    def _get_with_retries(self, url: str) -> str:
        attempt = 0
        while True:
            attempt += 1
            try:
                response = self.session.get(url, timeout=self.timeout)
            except requests.RequestException as exc:
                if attempt >= self.max_retries:
                    logger.warning("Stooq request failed: %s", exc)
                    return ""
                sleep_for = min(2 ** attempt, 60)
                logger.warning("Stooq request error: %s. Retrying in %ss", exc, sleep_for)
                time.sleep(sleep_for)
                continue
            if response.status_code >= 500 and attempt < self.max_retries:
                sleep_for = min(2 ** attempt, 60)
                logger.warning("Stooq server error %s. Retrying in %ss", response.status_code, sleep_for)
                time.sleep(sleep_for)
                continue
            if response.status_code == 404:
                return ""
            response.raise_for_status()
            return response.text or ""


class YahooFinanceProvider:
    def __init__(
        self,
        *,
        max_retries: int = 3,
        timeout: int = 45,
    ) -> None:
        self.max_retries = max(1, max_retries)
        self.timeout = max(1, timeout)

    def fetch_prices_daily(
        self,
        symbol: str,
        start_date: date,
        end_date: date,
    ) -> list[DailyBar]:
        attempt = 0
        while True:
            attempt += 1
            try:
                import yfinance as yf

                history = yf.download(
                    symbol,
                    start=start_date.isoformat(),
                    end=(end_date + timedelta(days=1)).isoformat(),
                    interval="1d",
                    auto_adjust=False,
                    actions=False,
                    progress=False,
                    threads=False,
                    timeout=self.timeout,
                )
            except Exception as exc:  # noqa: BLE001
                if attempt >= self.max_retries:
                    logger.warning("Yahoo Finance request failed for %s: %s", symbol, exc)
                    return []
                sleep_for = min(2 ** attempt, 60)
                logger.warning("Yahoo Finance request error for %s: %s. Retrying in %ss", symbol, exc, sleep_for)
                time.sleep(sleep_for)
                continue

            if history is None or getattr(history, "empty", True):
                return []
            if getattr(history.columns, "nlevels", 1) > 1:
                history = history.copy()
                history.columns = history.columns.get_level_values(0)

            bars: list[DailyBar] = []
            for idx, row in history.iterrows():
                try:
                    day = idx.date()
                except AttributeError:
                    day = idx
                if day < start_date or day > end_date:
                    continue
                bars.append(
                    DailyBar(
                        date=day.isoformat(),
                        open=_parse_float(row.get("Open")),
                        high=_parse_float(row.get("High")),
                        low=_parse_float(row.get("Low")),
                        close=_parse_float(row.get("Close")) or _parse_float(row.get("Adj Close")),
                        volume=_parse_int(row.get("Volume")),
                        source="yahoo",
                    )
                )
                if bars[-1].open is None and bars[-1].high is None and bars[-1].low is None and bars[-1].close is None:
                    bars.pop()
            bars.sort(key=lambda b: b.date)
            return bars


def ensure_prices(
    conn: sqlite3.Connection,
    *,
    security_id: int,
    start_date: date,
    end_date: date,
    timeout: int = 45,
    max_retries: int = 3,
) -> int:
    security = db.get_security_by_id(conn, security_id)
    if not security:
        logger.warning("Security %s not found. Skipping price backfill.", security_id)
        return 0

    stooq_symbol = get_price_symbol(
        security_id,
        security["ticker_primary"],
        security["ticker_reported"],
        provider_name="stooq",
    )
    yahoo_symbol = get_price_symbol(
        security_id,
        security["ticker_primary"],
        security["ticker_reported"],
        provider_name="yahoo",
    )
    if not stooq_symbol and not yahoo_symbol:
        logger.warning("Security %s has no ticker symbol. Skipping price backfill.", security_id)
        return 0

    min_existing, max_existing = db.get_price_date_bounds(conn, security_id=security_id)
    ranges: list[tuple[date, date]] = []
    if not min_existing or not max_existing:
        ranges.append((start_date, end_date))
    else:
        min_date = datetime.strptime(min_existing, "%Y-%m-%d").date()
        max_date = datetime.strptime(max_existing, "%Y-%m-%d").date()
        if start_date < min_date:
            ranges.append((start_date, min_date - timedelta(days=1)))
        if end_date > max_date:
            ranges.append((max_date + timedelta(days=1), end_date))

    inserted = 0
    now_iso = datetime.utcnow().isoformat()
    stooq_timeout = max(1, timeout)
    stooq_retries = max(1, max_retries)
    if ranges:
        stooq = StooqProvider(timeout=stooq_timeout, max_retries=stooq_retries)
        yahoo = YahooFinanceProvider(timeout=stooq_timeout, max_retries=stooq_retries)
        historical_sources: set[str] = set()
        for range_start, range_end in ranges:
            if range_start > range_end:
                continue
            bars: list[DailyBar] = []
            if stooq_symbol:
                bars = stooq.fetch_prices_daily(stooq_symbol, range_start, range_end)
            if not bars and yahoo_symbol:
                bars = yahoo.fetch_prices_daily(yahoo_symbol, range_start, range_end)
            if not bars:
                continue
            historical_sources.update({bar.source for bar in bars})
            rows = [
                {
                    "date": bar.date,
                    "open": bar.open,
                    "high": bar.high,
                    "low": bar.low,
                    "close": bar.close,
                    "volume": bar.volume,
                    "source": bar.source,
                }
                for bar in bars
            ]
            inserted += db.upsert_prices_daily(conn, security_id=security_id, rows=rows)
        if inserted:
            history_source = next(iter(historical_sources)) if len(historical_sources) == 1 else "mixed"
            db.mark_history_backfilled(conn, security_id=security_id, when=now_iso, source=history_source)
        else:
            _log_stooq_miss(
                security_id=security_id,
                symbol=stooq_symbol or yahoo_symbol or "",
                start_date=start_date,
                end_date=end_date,
                ticker_primary=security["ticker_primary"],
                ticker_reported=security["ticker_reported"],
            )
    return inserted


def fetch_prices_from_db(
    conn: sqlite3.Connection,
    *,
    security_id: int,
    start_date: date,
    end_date: date,
) -> Iterable[dict]:
    rows = conn.execute(
        """
        SELECT date, open, high, low, close, volume, source
        FROM prices_daily
        WHERE security_id = ?
          AND date BETWEEN ? AND ?
        ORDER BY date;
        """,
        (security_id, start_date.isoformat(), end_date.isoformat()),
    ).fetchall()
    for row in rows:
        yield dict(row)


def _parse_float(value: Optional[str]) -> Optional[float]:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _parse_int(value: Optional[str]) -> Optional[int]:
    if value is None:
        return None
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def _to_stooq_symbol(symbol: str) -> str:
    sym = symbol.strip().lower()
    if "." in sym:
        if sym.endswith((".us", ".uk", ".de", ".pl", ".fr", ".jp", ".hk", ".ca", ".au", ".eu")):
            return sym
        sym = sym.replace(".", "-")
    if "." not in sym:
        sym = f"{sym}.us"
    return sym


def load_price_symbol_overrides(path: Optional[Path] = None) -> dict[tuple[int, str], PriceSymbolOverride]:
    csv_path = path or config.PRICE_SYMBOL_OVERRIDES_PATH
    if not csv_path.exists():
        return {}
    overrides: dict[tuple[int, str], PriceSymbolOverride] = {}
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            try:
                security_id = int((row.get("security_id") or "").strip())
            except ValueError:
                continue
            provider = (row.get("provider") or "stooq").strip().lower()
            symbol = (row.get("symbol") or "").strip()
            if not symbol:
                continue
            overrides[(security_id, provider)] = PriceSymbolOverride(
                security_id=security_id,
                provider=provider,
                symbol=symbol,
                note=(row.get("note") or "").strip(),
            )
    return overrides


def get_price_symbol(
    security_id: int,
    ticker_primary: Optional[str],
    ticker_reported: Optional[str],
    *,
    provider_name: str,
) -> Optional[str]:
    overrides = load_price_symbol_overrides()
    override = overrides.get((security_id, provider_name.lower()))
    if override:
        return override.symbol
    return ticker_primary or ticker_reported


def _log_stooq_miss(
    *,
    security_id: int,
    symbol: str,
    start_date: date,
    end_date: date,
    ticker_primary: Optional[str],
    ticker_reported: Optional[str],
) -> None:
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = config.DATA_DIR / "stooq_miss.csv"
    is_new = not path.exists()
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        if is_new:
            writer.writerow(
                ["timestamp", "security_id", "symbol", "ticker_primary", "ticker_reported", "start_date", "end_date"]
            )
        writer.writerow(
            [
                datetime.utcnow().isoformat(),
                security_id,
                symbol,
                ticker_primary or "",
                ticker_reported or "",
                start_date.isoformat(),
                end_date.isoformat(),
            ]
        )
