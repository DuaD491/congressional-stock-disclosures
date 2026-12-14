import logging
import re
import sqlite3
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

import pdfplumber

from . import config, db

logger = logging.getLogger(__name__)

AMOUNT_PATTERN = re.compile(r"\$[\d,.]+(?:\.\d{2})?")
HOUSE_STATE_DISTRICT_PATTERN = re.compile(r"\bState/District:\s*([A-Z]{2})(\d{1,2}|AL)?\b", re.IGNORECASE)


@dataclass(frozen=True)
class HouseFilingMetadata:
    state: Optional[str]
    district: Optional[str]
    filing_date: Optional[str]


def initialize_normalized_schema(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS trades_normalized (
            id INTEGER PRIMARY KEY,
            parsed_transaction_id INTEGER NOT NULL UNIQUE,
            source TEXT NOT NULL,
            source_doc_id TEXT NOT NULL,
            source_url TEXT,
            chamber TEXT NOT NULL,
            name TEXT,
            state TEXT,
            district TEXT,
            filed_date TEXT,
            traded_date TEXT,
            reporting_delay_days INTEGER,
            transaction_type TEXT,
            ticker_reported TEXT,
            ticker_resolved TEXT,
            ticker_type TEXT,
            company TEXT,
            asset_description TEXT,
            asset_type TEXT,
            is_common_equity INTEGER NOT NULL DEFAULT 0,
            exclude_reason TEXT,
            trade_size_text TEXT,
            trade_size_min REAL,
            trade_size_max REAL,
            trade_size_mid REAL,
            owner TEXT,
            comment TEXT,
            raw_line TEXT,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );
        """
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_trades_normalized_filed_date ON trades_normalized(filed_date);"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_trades_normalized_traded_date ON trades_normalized(traded_date);"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_trades_normalized_ticker ON trades_normalized(ticker_resolved);"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_trades_normalized_exclude ON trades_normalized(exclude_reason);"
    )
    conn.execute(
        "CREATE TRIGGER IF NOT EXISTS trg_trades_normalized_updated_at AFTER UPDATE ON trades_normalized "
        "BEGIN UPDATE trades_normalized SET updated_at = CURRENT_TIMESTAMP WHERE id = NEW.id; END;"
    )
    conn.commit()


def rebuild_normalized_trades(
    conn: sqlite3.Connection,
    *,
    chamber: Optional[str] = None,
    year: Optional[int] = None,
) -> int:
    initialize_normalized_schema(conn)

    clauses = ["1 = 1"]
    params: list[object] = []
    if chamber:
        clauses.append("pt.chamber = ?")
        params.append(chamber)
    if year is not None:
        clauses.append("pt.year = ?")
        params.append(year)
    where = " AND ".join(clauses)

    if chamber or year is not None:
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
        conn.execute(
            f"DELETE FROM trades_normalized WHERE {' AND '.join(delete_clauses)};",
            delete_params,
        )
    else:
        conn.execute("DELETE FROM trades_normalized;")

    rows = conn.execute(
        f"""
        SELECT
            pt.id AS parsed_transaction_id,
            pt.chamber,
            pt.year,
            pt.doc_id,
            pt.purchase_date,
            pt.action,
            pt.ticker,
            pt.ticker_primary,
            pt.asset_name,
            pt.asset_type,
            pt.transaction_type,
            pt.asset,
            pt.amount,
            pt.raw_line,
            pt.comment,
            pt.owner,
            pt.asset_class,
            pt.is_equity,
            f.filer_name,
            f.filing_date,
            f.pdf_path
        FROM parsed_transactions pt
        LEFT JOIN filings f ON f.chamber = pt.chamber AND f.doc_id = pt.doc_id
        WHERE {where}
        ORDER BY pt.id;
        """,
        params,
    ).fetchall()

    house_metadata_cache: dict[str, HouseFilingMetadata] = {}
    normalized = []
    for row in rows:
        normalized.append(_normalize_row(row, house_metadata_cache))

    if normalized:
        conn.executemany(
            """
            INSERT INTO trades_normalized (
                parsed_transaction_id, source, source_doc_id, source_url, chamber, name, state, district,
                filed_date, traded_date, reporting_delay_days, transaction_type, ticker_reported,
                ticker_resolved, ticker_type, company, asset_description, asset_type, is_common_equity,
                exclude_reason, trade_size_text, trade_size_min, trade_size_max, trade_size_mid,
                owner, comment, raw_line
            ) VALUES (
                :parsed_transaction_id, :source, :source_doc_id, :source_url, :chamber, :name, :state, :district,
                :filed_date, :traded_date, :reporting_delay_days, :transaction_type, :ticker_reported,
                :ticker_resolved, :ticker_type, :company, :asset_description, :asset_type, :is_common_equity,
                :exclude_reason, :trade_size_text, :trade_size_min, :trade_size_max, :trade_size_mid,
                :owner, :comment, :raw_line
            );
            """,
            normalized,
        )
    conn.commit()
    return len(normalized)


def _normalize_row(row: sqlite3.Row, house_metadata_cache: dict[str, HouseFilingMetadata]) -> dict:
    chamber = row["chamber"]
    filed_date = _parse_date(row["filing_date"])
    ticker_reported = db.normalize_ticker_value(row["ticker"])
    ticker_resolved = db.normalize_ticker_value(row["ticker_primary"]) or ticker_reported
    transaction_type = _normalize_transaction_type(row["transaction_type"], row["action"])
    trade_size_min, trade_size_max, trade_size_mid = _parse_trade_size(row["amount"], row["raw_line"])
    state = None
    district = None

    if chamber == config.CHAMBER_HOUSE and row["pdf_path"]:
        metadata = _load_house_filing_metadata(Path(row["pdf_path"]), house_metadata_cache)
        state = metadata.state
        district = metadata.district
        filed_date = filed_date or metadata.filing_date

    traded_date = _parse_date(row["purchase_date"])
    delay = _date_diff_days(filed_date, traded_date)

    is_common_equity = 1 if row["is_equity"] else 0
    exclude_reason = _exclude_reason(
        transaction_type=transaction_type,
        asset_class=row["asset_class"],
        is_common_equity=bool(is_common_equity),
        ticker_resolved=ticker_resolved,
        filed_date=filed_date,
        traded_date=traded_date,
    )

    return {
        "parsed_transaction_id": row["parsed_transaction_id"],
        "source": "congress_ptr",
        "source_doc_id": row["doc_id"],
        "source_url": _source_url(chamber, row["year"], row["doc_id"]),
        "chamber": chamber,
        "name": row["filer_name"],
        "state": state,
        "district": district,
        "filed_date": filed_date,
        "traded_date": traded_date,
        "reporting_delay_days": delay,
        "transaction_type": transaction_type,
        "ticker_reported": ticker_reported,
        "ticker_resolved": ticker_resolved,
        "ticker_type": row["asset_class"],
        "company": row["asset_name"] or row["asset"],
        "asset_description": row["asset"],
        "asset_type": row["asset_type"] or row["asset_class"],
        "is_common_equity": is_common_equity,
        "exclude_reason": exclude_reason,
        "trade_size_text": row["amount"],
        "trade_size_min": trade_size_min,
        "trade_size_max": trade_size_max,
        "trade_size_mid": trade_size_mid,
        "owner": row["owner"],
        "comment": row["comment"],
        "raw_line": row["raw_line"],
    }


def _load_house_filing_metadata(
    pdf_path: Path,
    cache: dict[str, HouseFilingMetadata],
) -> HouseFilingMetadata:
    key = str(pdf_path)
    if key in cache:
        return cache[key]
    metadata = _extract_house_filing_metadata(pdf_path)
    cache[key] = metadata
    return metadata


def _extract_house_filing_metadata(pdf_path: Path) -> HouseFilingMetadata:
    if not pdf_path.exists():
        return HouseFilingMetadata(state=None, district=None, filing_date=None)
    try:
        with pdfplumber.open(pdf_path) as pdf:
            text = "\n".join(page.extract_text() or "" for page in pdf.pages)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed to read House filing metadata from %s: %s", pdf_path, exc)
        return HouseFilingMetadata(state=None, district=None, filing_date=None)

    match = HOUSE_STATE_DISTRICT_PATTERN.search(text)
    state = None
    district = None
    if match:
        state = match.group(1).upper()
        district_raw = (match.group(2) or "").upper()
        if district_raw:
            district = "AL" if district_raw == "AL" else district_raw.zfill(2)

    filing_date = _extract_house_signed_date(text)
    return HouseFilingMetadata(state=state, district=district, filing_date=filing_date)


def _extract_house_signed_date(text: str) -> Optional[str]:
    match = re.search(r"Digitally Signed:.*?,\s*(\d{1,2}/\d{1,2}/\d{4})", text, re.IGNORECASE | re.DOTALL)
    if not match:
        return None
    return _parse_date(match.group(1))


def _parse_date(value: Optional[str]) -> Optional[str]:
    if not value:
        return None
    value = value.strip()
    for fmt in ("%Y-%m-%d", "%m/%d/%Y", "%m/%d/%y"):
        try:
            return datetime.strptime(value, fmt).date().isoformat()
        except ValueError:
            continue
    return value or None


def _date_diff_days(later: Optional[str], earlier: Optional[str]) -> Optional[int]:
    if not later or not earlier:
        return None
    try:
        later_date = datetime.strptime(later, "%Y-%m-%d").date()
        earlier_date = datetime.strptime(earlier, "%Y-%m-%d").date()
    except ValueError:
        return None
    return (later_date - earlier_date).days


def _normalize_transaction_type(value: Optional[str], action: Optional[str]) -> Optional[str]:
    source = " ".join(filter(None, [value, action])).strip().lower()
    if not source:
        return None
    if source.startswith("p") or "purchase" in source:
        return "Purchase"
    if source.startswith("s") or "sale" in source:
        if "partial" in source:
            return "Sale (Partial)"
        if "full" in source:
            return "Sale (Full)"
        return "Sale"
    if "exchange" in source:
        return "Exchange"
    if "gift" in source:
        return "Gift"
    return value.strip() if value else action


def _parse_trade_size(amount_text: Optional[str], raw_line: Optional[str]) -> tuple[Optional[float], Optional[float], Optional[float]]:
    source = raw_line or amount_text or ""
    amounts = [_parse_amount_value(value) for value in AMOUNT_PATTERN.findall(source)]
    if not amounts and amount_text:
        amounts = [_parse_amount_value(value) for value in AMOUNT_PATTERN.findall(amount_text)]
    if not amounts:
        return None, None, None
    if len(amounts) == 1:
        value = amounts[0]
        return value, value, value
    low = min(amounts[:2])
    high = max(amounts[:2])
    return low, high, (low + high) / 2.0


def _parse_amount_value(value: str) -> float:
    return float(value.replace("$", "").replace(",", ""))


def _exclude_reason(
    *,
    transaction_type: Optional[str],
    asset_class: Optional[str],
    is_common_equity: bool,
    ticker_resolved: Optional[str],
    filed_date: Optional[str],
    traded_date: Optional[str],
) -> Optional[str]:
    if transaction_type != "Purchase":
        return "not_purchase"
    if asset_class == "crypto":
        return "crypto_not_relevant"
    if not is_common_equity:
        return "not_common_equity"
    if not ticker_resolved:
        return "missing_ticker"
    if not filed_date:
        return "missing_filed_date"
    if not traded_date:
        return "missing_traded_date"
    return None


def _source_url(chamber: str, year: int, doc_id: str) -> Optional[str]:
    if chamber == config.CHAMBER_HOUSE:
        return config.HOUSE_PDF_URL_TEMPLATE.format(year=year, doc_id=doc_id)
    return None
