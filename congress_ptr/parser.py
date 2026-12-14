import logging
import re
from pathlib import Path
from typing import Dict, List, Optional

import pdfplumber

from .classifier import classify_asset

logger = logging.getLogger(__name__)

DATE_PATTERN = re.compile(r"\b(\d{1,2}/\d{1,2}/\d{2,4})\b")
AMOUNT_PATTERN = re.compile(r"\$[\d,.]+(?:\.\d{2})?")
TRANSACTION_KEYWORDS = (
    "purchase",
    "sale",
    "exchange",
    "gift",
    "sale (partial)",
    "purchase (partial)",
    "sale (full)",
)

HOUSE_TICKER_PATTERN = re.compile(r"\(([A-Z][A-Z0-9.\-$]{0,9})\)\s*\[ST\]", re.IGNORECASE)
HOUSE_ACTION_TOKEN = re.compile(r"\b([SP])\b")
HOUSE_TICKER_PAREN_PATTERN = re.compile(r"\(([A-Z][A-Z0-9.\-$]{0,9})\)", re.IGNORECASE)


def parse_pdf_transactions(pdf_path: Path) -> List[dict]:
    """Heuristic parser: scans text lines for date + amount, infers transaction type keyword if present."""
    records: List[dict] = []
    if not pdf_path.exists():
        logger.warning("PDF missing for parse: %s", pdf_path)
        return records

    with pdfplumber.open(pdf_path) as pdf:
        for page_idx, page in enumerate(pdf.pages, start=1):
            try:
                text = page.extract_text() or ""
            except Exception as exc:  # noqa: BLE001
                logger.warning("Failed to extract page %s of %s: %s", page_idx, pdf_path, exc)
                continue
            lines = text.splitlines()
            for idx, line in enumerate(lines):
                rec = _parse_line(line)
                if rec:
                    combined_line = line
                    extra_lines = []
                    for offset in range(1, 6):
                        if idx + offset >= len(lines):
                            break
                        next_line = lines[idx + offset].strip()
                        if not next_line:
                            continue
                        if DATE_PATTERN.search(next_line) and AMOUNT_PATTERN.search(next_line):
                            break
                        if "[st]" in next_line.lower() or "[ct]" in next_line.lower():
                            extra_lines.append(next_line)
                            continue
                        if HOUSE_TICKER_PAREN_PATTERN.search(next_line):
                            extra_lines.append(next_line)
                    if extra_lines:
                        combined_line = f"{line} {' '.join(extra_lines)}"
                    rec["page_number"] = page_idx
                    rec["raw_line"] = combined_line.strip()
                    cls = classify_asset(rec.get("asset"), rec.get("raw_line"))
                    if not cls.is_equity:
                        continue
                    rec["asset_class"] = cls.asset_class
                    rec["is_equity"] = cls.is_equity
                    rec["action"] = _derive_action(rec.get("transaction_type"), rec.get("raw_line"))
                    ticker = _extract_house_ticker(rec.get("raw_line"))
                    if ticker:
                        rec["ticker"] = ticker
                    records.append(rec)
    return records


def parse_senate_pdf_transactions(pdf_path: Path) -> List[dict]:
    records: List[dict] = []
    if not pdf_path.exists():
        logger.warning("PDF missing for parse: %s", pdf_path)
        return records

    with pdfplumber.open(pdf_path) as pdf:
        for page_idx, page in enumerate(pdf.pages, start=1):
            try:
                tables = page.extract_tables() or []
            except Exception as exc:  # noqa: BLE001
                logger.warning("Failed to extract tables for page %s of %s: %s", page_idx, pdf_path, exc)
                continue

            for table in tables:
                if not table or len(table) < 2:
                    continue
                header_idx = _find_senate_header_index(table)
                if header_idx is None:
                    continue

                header = table[header_idx]
                header_map = _build_senate_header_map(header)
                if not header_map:
                    continue

                for row in table[header_idx + 1 :]:
                    rec = _parse_senate_row(row, header_map)
                    if not rec:
                        continue
                    rec["page_number"] = page_idx
                    rec["raw_line"] = " | ".join(
                        [
                            rec.get("transaction_number", ""),
                            rec.get("purchase_date", ""),
                            rec.get("owner", ""),
                            rec.get("ticker", ""),
                            rec.get("asset_name", ""),
                            rec.get("asset_type", ""),
                            rec.get("transaction_type", ""),
                            rec.get("amount", ""),
                            rec.get("comment", ""),
                        ]
                    ).strip(" |")
                    cls = classify_asset(rec.get("asset"), rec.get("raw_line"))
                    senate_stock_row = rec.get("asset_type", "").strip().lower() == "stock"
                    if not cls.is_equity and not senate_stock_row:
                        continue
                    rec["asset_class"] = "stock" if senate_stock_row else cls.asset_class
                    rec["is_equity"] = True if senate_stock_row else cls.is_equity
                    rec["action"] = _derive_action(rec.get("transaction_type"), rec.get("raw_line"))
                    records.append(rec)
    return records


def _parse_line(line: str) -> Optional[dict]:
    lower = line.lower()
    date_match = DATE_PATTERN.search(line)
    amounts = AMOUNT_PATTERN.findall(line)
    if not date_match or not amounts:
        return None

    transaction_type = None
    for keyword in TRANSACTION_KEYWORDS:
        if keyword in lower:
            transaction_type = keyword
            break

    asset = line
    return {
        "purchase_date": date_match.group(1),
        "transaction_type": transaction_type,
        "asset": asset.strip(),
        "amount": _average_amounts(amounts),
    }


def _parse_amount_value(amount: str) -> float:
    return float(amount.replace("$", "").replace(",", ""))


def _format_amount(value: float) -> str:
    return f"${value:,.2f}"


def _average_amounts(amounts: List[str]) -> str:
    if not amounts:
        return ""
    if len(amounts) == 1:
        return amounts[0]
    values = [_parse_amount_value(amount) for amount in amounts[:2]]
    avg = sum(values) / 2.0
    return _format_amount(avg)


def _normalize_amount_text(amount_text: str) -> str:
    if not amount_text:
        return ""
    amounts = AMOUNT_PATTERN.findall(amount_text)
    if not amounts:
        return amount_text.strip()
    if len(amounts) == 1:
        lowered = amount_text.lower()
        if "over" in lowered or "under" in lowered:
            return amount_text.strip()
        return amounts[0]
    values = [_parse_amount_value(amount) for amount in amounts[:2]]
    avg = sum(values) / 2.0
    return _format_amount(avg)


def _extract_house_ticker(line: Optional[str]) -> Optional[str]:
    if not line:
        return None
    match = HOUSE_TICKER_PATTERN.search(line)
    if match:
        return match.group(1).upper()
    fallback = HOUSE_TICKER_PAREN_PATTERN.search(line)
    if not fallback:
        return None
    return fallback.group(1).upper()


def _derive_action(transaction_type: Optional[str], raw_line: Optional[str]) -> Optional[str]:
    source = (transaction_type or "").strip()
    if source:
        lower = source.lower()
        is_sale = lower.startswith("s") or "sale" in lower
        is_purchase = lower.startswith("p") or "purchase" in lower
        if is_sale:
            if "full" in lower:
                return "S(full)"
            if "partial" in lower:
                return "S(partial)"
            return "S"
        if is_purchase:
            return "P"

    if not raw_line:
        return None
    token = HOUSE_ACTION_TOKEN.search(raw_line)
    if not token:
        return None
    return "S" if token.group(1).upper() == "S" else "P"


def _normalize_cell(value: Optional[str]) -> str:
    if value is None:
        return ""
    return re.sub(r"\s+", " ", value).strip()


def _find_senate_header_index(table: List[List[Optional[str]]]) -> Optional[int]:
    for idx, row in enumerate(table):
        condensed = " ".join(re.sub(r"\s+", "", _normalize_cell(cell).lower()) for cell in row if cell)
        if "transactiondate" in condensed and "assetname" in condensed and "amount" in condensed:
            return idx
    return None


def _build_senate_header_map(header: List[Optional[str]]) -> Dict[str, int]:
    wanted = {
        "#": "transaction_number",
        "transactiondate": "purchase_date",
        "owner": "owner",
        "ticker": "ticker",
        "assetname": "asset_name",
        "assettype": "asset_type",
        "type": "transaction_type",
        "amount": "amount",
        "comment": "comment",
    }
    header_map: Dict[str, int] = {}
    for idx, cell in enumerate(header):
        key = _normalize_cell(cell).lower()
        condensed = re.sub(r"\s+", "", key)
        if condensed in wanted:
            header_map[wanted[condensed]] = idx
    return header_map


def _parse_senate_row(row: List[Optional[str]], header_map: Dict[str, int]) -> Optional[dict]:
    if not row:
        return None
    def get(field: str) -> str:
        idx = header_map.get(field)
        if idx is None or idx >= len(row):
            return ""
        return _normalize_cell(row[idx])

    asset_type = get("asset_type")
    if asset_type.lower() != "stock":
        return None

    asset_name = get("asset_name")
    transaction_type = get("transaction_type")
    amount = get("amount")
    purchase_date = get("purchase_date")
    if not purchase_date or not amount:
        return None

    return {
        "transaction_number": get("transaction_number"),
        "purchase_date": purchase_date,
        "owner": get("owner"),
        "ticker": get("ticker"),
        "asset_name": asset_name,
        "asset_type": asset_type,
        "transaction_type": transaction_type,
        "amount": _normalize_amount_text(amount),
        "comment": get("comment"),
        "asset": asset_name,
    }
