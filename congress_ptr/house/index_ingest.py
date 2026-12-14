import csv
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional

from .. import config, db

logger = logging.getLogger(__name__)

FIELD_ALIASES: Dict[str, tuple[str, ...]] = {
    "doc_id": ("docid", "doc id", "doc", "document_id", "document id", "doc_id", "docid"),
    "filer_name": (
        "name",
        "filer",
        "member",
        "reporting person",
        "reporting person name",
        "filer name",
    ),
    "filing_date": (
        "date",
        "filed",
        "filed_date",
        "filed date",
        "filing date",
        "transaction date",
    ),
    "category": (
        "category",
        "filing_type",
        "filing type",
        "report type",
        "type",
        "filingtype",
    ),
}


def _get_field(row: dict, key: str) -> Optional[str]:
    aliases = FIELD_ALIASES[key]
    for candidate in aliases:
        for actual_key in row.keys():
            if actual_key.lower().strip() == candidate:
                value = row.get(actual_key)
                if value is not None:
                    return str(value).strip() or None
    return None


def _compose_name(row: dict) -> Optional[str]:
    parts = []
    for key in ("prefix", "first", "middle", "last", "suffix"):
        for actual_key in row.keys():
            if actual_key.lower().strip() == key:
                val = str(row.get(actual_key) or "").strip()
                if val:
                    parts.append(val)
                break
    if parts:
        return " ".join(parts)
    return None


def _normalize_date(value: Optional[str]) -> Optional[str]:
    if not value:
        return None
    value = value.strip()
    for fmt in ("%m/%d/%Y", "%Y-%m-%d", "%m/%d/%y"):
        try:
            return datetime.strptime(value, fmt).date().isoformat()
        except ValueError:
            continue
    return value


def ingest_house_index(
    *,
    index_file: Path,
    year: int,
    db_path: Optional[Path] = None,
) -> int:
    conn = db.get_connection(db_path)
    chamber = config.CHAMBER_HOUSE
    inserted = 0

    with index_file.open("r", newline="", encoding="utf-8") as f:
        sample = f.read(4096)
        f.seek(0)
        try:
            dialect = csv.Sniffer().sniff(sample)
            delimiter = dialect.delimiter
        except Exception:  # noqa: BLE001
            delimiter = "\t" if "\t" in sample else ","

        reader = csv.DictReader(f, delimiter=delimiter)
        if not reader.fieldnames:
            raise ValueError("Index file is empty or missing headers")
        for row in reader:
            doc_id = _get_field(row, "doc_id")
            if not doc_id:
                continue
            filer_name = _get_field(row, "filer_name") or _compose_name(row)
            filing_date = _normalize_date(_get_field(row, "filing_date"))
            category = _get_field(row, "category")
            db.upsert_filing(
                conn,
                chamber=chamber,
                year=year,
                doc_id=doc_id,
                filer_name=filer_name,
                filing_date=filing_date,
                category=category,
                source_index=str(index_file),
            )
            inserted += 1

    logger.info("Ingested %s records from %s", inserted, index_file)
    return inserted
