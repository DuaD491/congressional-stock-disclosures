import re
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Iterable, Optional, Sequence

from . import config
from .classifier import classify_asset

MISSING_TICKER_VALUES = {"", "-", "--", "N/A", "NA", "NONE", "UNKNOWN", "NULL"}


def derive_senator_name(doc_id: str) -> Optional[str]:
    match = re.match(r"^senate_ptr_\d{2}-\d{2}-\d{4}_(.+?)_Senator(?:_|$)", doc_id)
    if not match:
        return None
    raw = match.group(1).replace("_", " ")
    return " ".join(raw.split())


def derive_senate_filing_date(doc_id: str) -> Optional[str]:
    match = re.match(r"^senate_ptr_(\d{2}-\d{2}-\d{4})(?:_|$)", doc_id)
    if not match:
        return None
    try:
        return datetime.strptime(match.group(1), "%m-%d-%Y").date().isoformat()
    except ValueError:
        return None


def normalize_ticker_value(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    cleaned = value.strip().upper()
    if cleaned in MISSING_TICKER_VALUES:
        return None
    return cleaned or None


def infer_ticker_from_asset_name(asset_name: Optional[str]) -> Optional[str]:
    if not asset_name:
        return None
    text = " ".join(asset_name.strip().split())
    if not text:
        return None

    direct = re.fullmatch(r"[A-Z]{1,6}(?:[.-][A-Z]{1,3})?", text.upper())
    if direct:
        return direct.group(0)

    prefix = re.match(r"^([A-Z]{1,6}(?:[.-][A-Z]{1,3})?)\s+-\s+", text.upper())
    if prefix:
        return prefix.group(1)

    suffix = re.search(r"\(([A-Z]{1,6}(?:[.-][A-Z]{1,3})?)\)\s*$", text.upper())
    if suffix:
        return suffix.group(1)

    return None


def get_connection(db_path: Optional[Path] = None) -> sqlite3.Connection:
    db_path = db_path or config.DEFAULT_DB_PATH
    config.ensure_directories()
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    initialize_schema(conn)
    return conn


def initialize_schema(conn: sqlite3.Connection) -> None:
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("""
        CREATE TABLE IF NOT EXISTS filings (
            id INTEGER PRIMARY KEY,
            chamber TEXT NOT NULL,
            year INTEGER NOT NULL,
            doc_id TEXT NOT NULL,
            filer_name TEXT,
            filing_date TEXT,
            category TEXT,
            source_index TEXT,
            status TEXT NOT NULL DEFAULT 'pending',
            pdf_path TEXT,
            sha256 TEXT,
            last_attempted_at TEXT,
            downloaded_at TEXT,
            error TEXT,
            parsed_at TEXT,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );
    """)
    _ensure_column(conn, "filings", "parsed_at", "TEXT")
    conn.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_filings_unique ON filings(chamber, doc_id);"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_filings_status ON filings(status, year, chamber);"
    )
    conn.execute(
        "CREATE TRIGGER IF NOT EXISTS trg_filings_updated_at AFTER UPDATE ON filings "
        "BEGIN UPDATE filings SET updated_at = CURRENT_TIMESTAMP WHERE id = NEW.id; END;"
    )

    conn.execute("""
        CREATE TABLE IF NOT EXISTS parsed_transactions (
            id INTEGER PRIMARY KEY,
            chamber TEXT NOT NULL,
            year INTEGER NOT NULL,
            doc_id TEXT NOT NULL,
            filing_type TEXT,
            transaction_number TEXT,
            purchase_date TEXT,
            action TEXT,
            owner TEXT,
            ticker TEXT,
            figi TEXT,
            ticker_primary TEXT,
            security_id INTEGER,
            asset_name TEXT,
            asset_type TEXT,
            transaction_type TEXT,
            asset TEXT,
            amount TEXT,
            page_number INTEGER,
            raw_line TEXT,
            comment TEXT,
            asset_class TEXT,
            is_equity INTEGER,
            parsed_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );
    """)
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_parsed_doc ON parsed_transactions(chamber, doc_id);"
    )
    _ensure_column(conn, "parsed_transactions", "transaction_number", "TEXT")
    _ensure_column(conn, "parsed_transactions", "filing_type", "TEXT")
    _ensure_column(conn, "parsed_transactions", "action", "TEXT")
    _ensure_column(conn, "parsed_transactions", "asset_class", "TEXT")
    _ensure_column(conn, "parsed_transactions", "is_equity", "INTEGER")
    _ensure_column(conn, "parsed_transactions", "owner", "TEXT")
    _ensure_column(conn, "parsed_transactions", "ticker", "TEXT")
    _ensure_column(conn, "parsed_transactions", "figi", "TEXT")
    _ensure_column(conn, "parsed_transactions", "ticker_primary", "TEXT")
    _ensure_column(conn, "parsed_transactions", "security_id", "INTEGER")
    _ensure_column(conn, "parsed_transactions", "asset_name", "TEXT")
    _ensure_column(conn, "parsed_transactions", "asset_type", "TEXT")
    _ensure_column(conn, "parsed_transactions", "comment", "TEXT")
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_parsed_security ON parsed_transactions(security_id, purchase_date);"
    )
    conn.commit()

    conn.execute("""
        CREATE TABLE IF NOT EXISTS securities (
            id INTEGER PRIMARY KEY,
            figi TEXT,
            ticker_primary TEXT,
            ticker_reported TEXT,
            name TEXT,
            market_sector TEXT,
            security_type TEXT,
            av_full_done INTEGER NOT NULL DEFAULT 0,
            av_full_done_at TEXT,
            av_last_compact_at TEXT,
            history_backfilled INTEGER NOT NULL DEFAULT 0,
            history_source TEXT,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );
    """)
    conn.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_securities_figi "
        "ON securities(figi) WHERE figi IS NOT NULL;"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_securities_ticker_primary "
        "ON securities(ticker_primary);"
    )
    conn.execute(
        "CREATE TRIGGER IF NOT EXISTS trg_securities_updated_at AFTER UPDATE ON securities "
        "BEGIN UPDATE securities SET updated_at = CURRENT_TIMESTAMP WHERE id = NEW.id; END;"
    )
    _ensure_column(conn, "securities", "av_full_done", "INTEGER")
    _ensure_column(conn, "securities", "av_full_done_at", "TEXT")
    _ensure_column(conn, "securities", "av_last_compact_at", "TEXT")
    _ensure_column(conn, "securities", "history_backfilled", "INTEGER")
    _ensure_column(conn, "securities", "history_source", "TEXT")
    _ensure_column(conn, "securities", "yahoo_sector", "TEXT")
    _ensure_column(conn, "securities", "yahoo_industry", "TEXT")
    _ensure_column(conn, "securities", "yahoo_quote_type", "TEXT")
    _ensure_column(conn, "securities", "yahoo_long_name", "TEXT")
    _ensure_column(conn, "securities", "sector_source", "TEXT")
    _ensure_column(conn, "securities", "sector_updated_at", "TEXT")
    conn.commit()

    conn.execute("""
        CREATE TABLE IF NOT EXISTS securities_figi_map (
            id INTEGER PRIMARY KEY,
            ticker_reported TEXT NOT NULL,
            exch_code TEXT NOT NULL DEFAULT 'US',
            country_code TEXT NOT NULL DEFAULT 'US',
            figi TEXT,
            ticker_primary TEXT,
            name TEXT,
            market_sector TEXT,
            security_type TEXT,
            status TEXT NOT NULL DEFAULT 'not_found',
            last_queried_at TEXT,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );
    """)
    conn.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_figi_map_unique "
        "ON securities_figi_map(ticker_reported, exch_code, country_code);"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_figi_map_status ON securities_figi_map(status);"
    )
    conn.execute(
        "CREATE TRIGGER IF NOT EXISTS trg_figi_map_updated_at AFTER UPDATE ON securities_figi_map "
        "BEGIN UPDATE securities_figi_map SET updated_at = CURRENT_TIMESTAMP WHERE id = NEW.id; END;"
    )
    _ensure_column(conn, "securities_figi_map", "ticker_primary", "TEXT")
    _ensure_column(conn, "securities_figi_map", "market_sector", "TEXT")
    _ensure_column(conn, "securities_figi_map", "security_type", "TEXT")
    _ensure_column(conn, "securities_figi_map", "last_queried_at", "TEXT")
    _ensure_column(conn, "securities_figi_map", "exch_code", "TEXT")
    _ensure_column(conn, "securities_figi_map", "country_code", "TEXT")
    conn.commit()

    conn.execute("""
        CREATE TABLE IF NOT EXISTS prices_daily (
            id INTEGER PRIMARY KEY,
            security_id INTEGER NOT NULL,
            date TEXT NOT NULL,
            open REAL,
            high REAL,
            low REAL,
            close REAL,
            volume INTEGER,
            source TEXT,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );
    """)
    conn.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_prices_daily_unique "
        "ON prices_daily(security_id, date);"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_prices_daily_security_date "
        "ON prices_daily(security_id, date);"
    )
    conn.execute(
        "CREATE TRIGGER IF NOT EXISTS trg_prices_daily_updated_at AFTER UPDATE ON prices_daily "
        "BEGIN UPDATE prices_daily SET updated_at = CURRENT_TIMESTAMP WHERE id = NEW.id; END;"
    )
    conn.commit()


def upsert_filing(
    conn: sqlite3.Connection,
    *,
    chamber: str,
    year: int,
    doc_id: str,
    filer_name: Optional[str],
    filing_date: Optional[str],
    category: Optional[str],
    source_index: Optional[str],
) -> None:
    conn.execute(
        """
        INSERT INTO filings (chamber, year, doc_id, filer_name, filing_date, category, source_index)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(chamber, doc_id) DO UPDATE SET
            year=excluded.year,
            filer_name=COALESCE(excluded.filer_name, filings.filer_name),
            filing_date=COALESCE(excluded.filing_date, filings.filing_date),
            category=COALESCE(excluded.category, filings.category),
            source_index=COALESCE(excluded.source_index, filings.source_index)
        ;
        """,
        (chamber, year, doc_id, filer_name, filing_date, category, source_index),
    )
    conn.commit()


def update_download_status(
    conn: sqlite3.Connection,
    *,
    chamber: str,
    doc_id: str,
    status: str,
    pdf_path: Optional[str] = None,
    sha256: Optional[str] = None,
    error: Optional[str] = None,
    downloaded_at: Optional[str] = None,
    last_attempted_at: Optional[str] = None,
) -> None:
    conn.execute(
        """
        UPDATE filings
        SET status=?, pdf_path=COALESCE(?, pdf_path), sha256=COALESCE(?, sha256),
            error=?, downloaded_at=COALESCE(?, downloaded_at), last_attempted_at=COALESCE(?, last_attempted_at)
        WHERE chamber=? AND doc_id=?;
        """,
        (status, pdf_path, sha256, error, downloaded_at, last_attempted_at, chamber, doc_id),
    )
    conn.commit()


def replace_parsed_transactions(
    conn: sqlite3.Connection,
    *,
    chamber: str,
    year: int,
    doc_id: str,
    records: Sequence[dict],
    filing_type: Optional[str] = None,
) -> None:
    conn.execute(
        "DELETE FROM parsed_transactions WHERE chamber=? AND doc_id=?;",
        (chamber, doc_id),
    )
    conn.executemany(
        """
        INSERT INTO parsed_transactions (
            chamber, year, doc_id, filing_type, transaction_number, purchase_date, action, owner, ticker, figi, ticker_primary,
            security_id, asset_name, asset_type, transaction_type, asset, amount, page_number, raw_line, comment, asset_class, is_equity
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
        """,
        [
            (
                chamber,
                year,
                doc_id,
                filing_type,
                rec.get("transaction_number"),
                rec.get("purchase_date"),
                rec.get("action"),
                rec.get("owner"),
                rec.get("ticker"),
                rec.get("figi"),
                rec.get("ticker_primary"),
                rec.get("security_id"),
                rec.get("asset_name"),
                rec.get("asset_type"),
                rec.get("transaction_type"),
                rec.get("asset"),
                rec.get("amount"),
                rec.get("page_number"),
                rec.get("raw_line"),
                rec.get("comment"),
                rec.get("asset_class"),
                rec.get("is_equity"),
            )
            for rec in records
        ],
    )
    conn.execute(
        "UPDATE filings SET parsed_at=CURRENT_TIMESTAMP WHERE chamber=? AND doc_id=?;",
        (chamber, doc_id),
    )
    conn.commit()


def _ensure_column(conn: sqlite3.Connection, table: str, column: str, decl: str) -> None:
    cols = [row[1] for row in conn.execute(f"PRAGMA table_info({table});").fetchall()]
    if column not in cols:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {decl};")


def iter_filings(
    conn: sqlite3.Connection,
    *,
    chamber: str,
    year: Optional[int] = None,
    statuses: Optional[Iterable[str]] = None,
    categories: Optional[Iterable[str]] = None,
) -> Iterable[sqlite3.Row]:
    clauses = ["chamber = ?"]
    params = [chamber]
    if year is not None:
        clauses.append("year = ?")
        params.append(year)
    if statuses:
        placeholders = ",".join("?" for _ in statuses)
        clauses.append(f"status IN ({placeholders})")
        params.extend(list(statuses))
    if categories:
        placeholders = ",".join("?" for _ in categories)
        clauses.append(f"category IN ({placeholders})")
        params.extend(list(categories))
    where = " AND ".join(clauses)
    query = f"SELECT * FROM filings WHERE {where} ORDER BY year, doc_id;"
    yield from conn.execute(query, params)


def classify_existing_transactions(
    conn: sqlite3.Connection,
    *,
    chamber: str,
    year: Optional[int] = None,
) -> int:
    clauses = ["chamber = ?"]
    params = [chamber]
    if year is not None:
        clauses.append("year = ?")
        params.append(year)
    where = " AND ".join(clauses)

    rows = conn.execute(
        f"SELECT id, asset, raw_line FROM parsed_transactions WHERE {where};",
        params,
    ).fetchall()

    updates = []
    for row in rows:
        cls = classify_asset(row["asset"], row["raw_line"])
        updates.append((cls.asset_class, int(cls.is_equity), row["id"]))

    if updates:
        conn.executemany(
            "UPDATE parsed_transactions SET asset_class=?, is_equity=? WHERE id=?;",
            updates,
        )
        conn.commit()
    return len(updates)


def get_status_counts(
    conn: sqlite3.Connection, *, chamber: str, year: Optional[int] = None
) -> dict:
    clauses = ["chamber = ?"]
    params = [chamber]
    if year is not None:
        clauses.append("year = ?")
        params.append(year)
    where = " AND ".join(clauses)
    rows = conn.execute(
        f"SELECT status, COUNT(*) as count FROM filings WHERE {where} GROUP BY status;",
        params,
    ).fetchall()
    return {row["status"]: row["count"] for row in rows}


def upsert_security_mapping(
    conn: sqlite3.Connection,
    *,
    ticker_reported: str,
    exch_code: str = "US",
    country_code: str = "US",
    figi: Optional[str] = None,
    ticker_primary: Optional[str] = None,
    name: Optional[str] = None,
    market_sector: Optional[str] = None,
    security_type: Optional[str] = None,
    status: str = "not_found",
    last_queried_at: Optional[str] = None,
) -> None:
    conn.execute(
        """
        INSERT INTO securities_figi_map (
            ticker_reported, exch_code, country_code, figi, ticker_primary, name,
            market_sector, security_type, status, last_queried_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(ticker_reported, exch_code, country_code) DO UPDATE SET
            figi=COALESCE(excluded.figi, securities_figi_map.figi),
            ticker_primary=COALESCE(excluded.ticker_primary, securities_figi_map.ticker_primary),
            name=COALESCE(excluded.name, securities_figi_map.name),
            market_sector=COALESCE(excluded.market_sector, securities_figi_map.market_sector),
            security_type=COALESCE(excluded.security_type, securities_figi_map.security_type),
            status=excluded.status,
            last_queried_at=COALESCE(excluded.last_queried_at, securities_figi_map.last_queried_at)
        ;
        """,
        (
            ticker_reported,
            exch_code,
            country_code,
            figi,
            ticker_primary,
            name,
            market_sector,
            security_type,
            status,
            last_queried_at,
        ),
    )
    conn.commit()


def resolve_security(
    conn: sqlite3.Connection,
    *,
    ticker: str,
    name: Optional[str] = None,
    exch_code: str = "US",
    country_code: str = "US",
) -> Optional[sqlite3.Row]:
    ticker = normalize_ticker_value(ticker)
    if not ticker:
        return None
    row = conn.execute(
        """
        SELECT * FROM securities_figi_map
        WHERE UPPER(ticker_reported) = UPPER(?)
          AND exch_code = ?
          AND country_code = ?
        ORDER BY CASE status
            WHEN 'resolved' THEN 1
            WHEN 'ambiguous' THEN 2
            WHEN 'not_found' THEN 3
            ELSE 4
        END
        LIMIT 1;
        """,
        (ticker, exch_code, country_code),
    ).fetchone()
    if row:
        return row
    if name:
        row = conn.execute(
            """
            SELECT * FROM securities_figi_map
            WHERE name = ?
              AND exch_code = ?
              AND country_code = ?
            ORDER BY CASE status
                WHEN 'resolved' THEN 1
                WHEN 'ambiguous' THEN 2
                WHEN 'not_found' THEN 3
                ELSE 4
            END
            LIMIT 1;
            """,
            (name, exch_code, country_code),
        ).fetchone()
        if row:
            return row
    return None


def enrich_transactions_with_figi(conn: sqlite3.Connection, exch_code: str = "US", country_code: str = "US") -> int:
    """
    Update parsed_transactions with FIGI and ticker_primary from mapping table.
    Adds columns if missing.
    Returns number of updated rows.
    """
    # Ensure columns exist
    _ensure_column(conn, "parsed_transactions", "figi", "TEXT")
    _ensure_column(conn, "parsed_transactions", "ticker_primary", "TEXT")
    _ensure_column(conn, "parsed_transactions", "security_id", "INTEGER")
    # Select all transactions
    rows = conn.execute(
        "SELECT id, ticker, asset_name FROM parsed_transactions WHERE ticker IS NOT NULL AND TRIM(ticker) != ''"
    ).fetchall()
    updates = []
    for row in rows:
        mapping = resolve_security(conn, ticker=row["ticker"], name=row["asset_name"], exch_code=exch_code, country_code=country_code)
        if mapping and mapping["figi"]:
            updates.append((mapping["figi"], mapping["ticker_primary"], row["id"]))
        else:
            updates.append((None, None, row["id"]))
    if updates:
        conn.executemany(
            "UPDATE parsed_transactions SET figi=?, ticker_primary=? WHERE id=?;",
            updates,
        )
        conn.commit()
    if updates:
        sync_securities_from_figi_map(conn)
        ensure_security_ids_for_transactions(conn)
    return len(updates)


def upsert_security(
    conn: sqlite3.Connection,
    *,
    figi: Optional[str],
    ticker_primary: Optional[str],
    ticker_reported: Optional[str],
    name: Optional[str],
    market_sector: Optional[str],
    security_type: Optional[str],
) -> int:
    row = None
    if figi:
        row = conn.execute(
            "SELECT id FROM securities WHERE figi = ?;",
            (figi,),
        ).fetchone()
    elif ticker_primary:
        row = conn.execute(
            "SELECT id FROM securities WHERE figi IS NULL AND ticker_primary = ?;",
            (ticker_primary,),
        ).fetchone()
    elif ticker_reported:
        row = conn.execute(
            "SELECT id FROM securities WHERE figi IS NULL AND ticker_reported = ?;",
            (ticker_reported,),
        ).fetchone()

    if row:
        conn.execute(
            """
            UPDATE securities
            SET figi=COALESCE(?, figi),
                ticker_primary=COALESCE(?, ticker_primary),
                ticker_reported=COALESCE(?, ticker_reported),
                name=COALESCE(?, name),
                market_sector=COALESCE(?, market_sector),
                security_type=COALESCE(?, security_type)
            WHERE id = ?;
            """,
            (
                figi,
                ticker_primary,
                ticker_reported,
                name,
                market_sector,
                security_type,
                row["id"],
            ),
        )
        conn.commit()
        return int(row["id"])

    conn.execute(
        """
        INSERT INTO securities (
            figi, ticker_primary, ticker_reported, name, market_sector, security_type
        ) VALUES (?, ?, ?, ?, ?, ?);
        """,
        (figi, ticker_primary, ticker_reported, name, market_sector, security_type),
    )
    conn.commit()
    return int(conn.execute("SELECT last_insert_rowid();").fetchone()[0])


def sync_securities_from_figi_map(conn: sqlite3.Connection) -> int:
    rows = conn.execute(
        """
        SELECT ticker_reported, figi, ticker_primary, name, market_sector, security_type
        FROM securities_figi_map
        WHERE figi IS NOT NULL;
        """
    ).fetchall()
    updated = 0
    for row in rows:
        upsert_security(
            conn,
            figi=row["figi"],
            ticker_primary=row["ticker_primary"],
            ticker_reported=row["ticker_reported"],
            name=row["name"],
            market_sector=row["market_sector"],
            security_type=row["security_type"],
        )
        updated += 1
    return updated


def ensure_security_ids_for_transactions(conn: sqlite3.Connection) -> int:
    rows = conn.execute(
        """
        SELECT id, ticker, figi, ticker_primary, asset_name
        FROM parsed_transactions
        WHERE security_id IS NULL
          AND (ticker IS NOT NULL OR figi IS NOT NULL OR asset_name IS NOT NULL);
        """
    ).fetchall()
    updates = []
    for row in rows:
        normalized_ticker = normalize_ticker_value(row["ticker"])
        normalized_primary = normalize_ticker_value(row["ticker_primary"])
        inferred_ticker = infer_ticker_from_asset_name(row["asset_name"])
        candidate_ticker = normalized_primary or normalized_ticker or inferred_ticker
        security_id = None
        if row["figi"]:
            sec = conn.execute(
                "SELECT id FROM securities WHERE figi = ?;",
                (row["figi"],),
            ).fetchone()
            if sec:
                security_id = sec["id"]
        if security_id is None:
            mapping = resolve_security(conn, ticker=candidate_ticker, name=row["asset_name"])
            if mapping:
                security_id = upsert_security(
                    conn,
                    figi=mapping["figi"],
                    ticker_primary=mapping["ticker_primary"],
                    ticker_reported=mapping["ticker_reported"],
                    name=mapping["name"],
                    market_sector=mapping["market_sector"],
                    security_type=mapping["security_type"],
                )
        if security_id is None and candidate_ticker:
            security_id = upsert_security(
                conn,
                figi=None,
                ticker_primary=candidate_ticker,
                ticker_reported=normalized_ticker or candidate_ticker,
                name=row["asset_name"],
                market_sector=None,
                security_type=None,
            )
        if security_id is not None:
            updates.append((security_id, row["id"]))

    if updates:
        conn.executemany(
            "UPDATE parsed_transactions SET security_id=? WHERE id=?;",
            updates,
        )
        conn.commit()
    return len(updates)


def repair_placeholder_security_ids(conn: sqlite3.Connection) -> int:
    placeholder_rows = conn.execute(
        """
        SELECT id, ticker_reported
        FROM securities
        WHERE figi IS NULL
          AND ticker_primary IS NULL
          AND ticker_reported IS NOT NULL;
        """
    ).fetchall()
    placeholder_ids = [
        row["id"]
        for row in placeholder_rows
        if normalize_ticker_value(row["ticker_reported"]) is None
    ]
    if not placeholder_ids:
        return 0

    placeholders = ",".join("?" for _ in placeholder_ids)
    tx_rows = conn.execute(
        f"""
        SELECT id, asset_name, asset
        FROM parsed_transactions
        WHERE security_id IN ({placeholders});
        """,
        placeholder_ids,
    ).fetchall()

    ticker_updates = []
    for row in tx_rows:
        inferred = infer_ticker_from_asset_name(row["asset_name"] or row["asset"])
        if inferred:
            ticker_updates.append((inferred, row["id"]))

    if ticker_updates:
        conn.executemany(
            "UPDATE parsed_transactions SET ticker=? WHERE id=?;",
            ticker_updates,
        )

    conn.execute(
        f"UPDATE parsed_transactions SET security_id=NULL WHERE security_id IN ({placeholders});",
        placeholder_ids,
    )
    conn.commit()

    updated = ensure_security_ids_for_transactions(conn)

    conn.execute(
        f"""
        DELETE FROM securities
        WHERE id IN ({placeholders})
          AND id NOT IN (
              SELECT DISTINCT security_id
              FROM parsed_transactions
              WHERE security_id IS NOT NULL
          );
        """,
        placeholder_ids,
    )
    conn.commit()
    return updated


def get_security_by_id(conn: sqlite3.Connection, security_id: int) -> Optional[sqlite3.Row]:
    return conn.execute(
        "SELECT * FROM securities WHERE id = ?;",
        (security_id,),
    ).fetchone()


def mark_av_full_done(conn: sqlite3.Connection, *, security_id: int, when: Optional[str]) -> None:
    conn.execute(
        "UPDATE securities SET av_full_done=1, av_full_done_at=COALESCE(?, av_full_done_at) WHERE id=?;",
        (when, security_id),
    )
    conn.commit()


def mark_av_compact_checked(conn: sqlite3.Connection, *, security_id: int, when: Optional[str]) -> None:
    conn.execute(
        "UPDATE securities SET av_last_compact_at=COALESCE(?, av_last_compact_at) WHERE id=?;",
        (when, security_id),
    )
    conn.commit()


def mark_history_backfilled(
    conn: sqlite3.Connection,
    *,
    security_id: int,
    when: Optional[str],
    source: Optional[str],
) -> None:
    conn.execute(
        """
        UPDATE securities
        SET history_backfilled=1,
            history_source=COALESCE(?, history_source)
        WHERE id=?;
        """,
        (source, security_id),
    )
    conn.commit()


def get_security_by_ticker(conn: sqlite3.Connection, ticker: str) -> Optional[sqlite3.Row]:
    if not ticker:
        return None
    return conn.execute(
        """
        SELECT * FROM securities
        WHERE UPPER(ticker_primary) = UPPER(?)
           OR UPPER(ticker_reported) = UPPER(?)
        ORDER BY CASE WHEN figi IS NOT NULL THEN 0 ELSE 1 END
        LIMIT 1;
        """,
        (ticker, ticker),
    ).fetchone()


def upsert_prices_daily(
    conn: sqlite3.Connection,
    *,
    security_id: int,
    rows: Sequence[dict],
) -> int:
    if not rows:
        return 0
    conn.executemany(
        """
        INSERT INTO prices_daily (
            security_id, date, open, high, low, close, volume, source
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(security_id, date) DO UPDATE SET
            open=excluded.open,
            high=excluded.high,
            low=excluded.low,
            close=excluded.close,
            volume=excluded.volume,
            source=excluded.source,
            updated_at=CURRENT_TIMESTAMP;
        """,
        [
            (
                security_id,
                row["date"],
                row.get("open"),
                row.get("high"),
                row.get("low"),
                row.get("close"),
                row.get("volume"),
                row.get("source"),
            )
            for row in rows
        ],
    )
    conn.commit()
    return len(rows)


def get_price_date_bounds(
    conn: sqlite3.Connection,
    *,
    security_id: int,
) -> tuple[Optional[str], Optional[str]]:
    row = conn.execute(
        """
        SELECT MIN(date) as min_date, MAX(date) as max_date
        FROM prices_daily
        WHERE security_id = ?;
        """,
        (security_id,),
    ).fetchone()
    if not row:
        return None, None
    return row["min_date"], row["max_date"]
