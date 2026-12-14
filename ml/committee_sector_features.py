import sqlite3
from functools import lru_cache
from pathlib import Path

import pandas as pd

from audit_committee_identity_matches import MANUAL_WIKIDATA_OVERRIDES, name_variants


DEFAULT_COMMITTEE_CSV = "data/processed/committee_memberships_us_combined_1993_2026.csv"
COMMITTEE_FEATURE_COLS = [
    "active_committee_count_trade_date",
    "committee_sector_match_count",
    "has_committee_sector_match",
]
COMMITTEE_AUDIT_COLS = [
    "active_committee_bucket_count_trade_date",
]
COMMITTEE_CATEGORICAL_COLS = ["committee_sector_match_level"]

EXTRA_WIKIDATA_OVERRIDES = {
    "rob bresnahan": "Q130963821",
    "robert bresnahan": "Q130963821",
    "robert bresnahan jr": "Q130963821",
    "valerie hoyle": "Q7909103",
    "val hoyle": "Q7909103",
    "peter allen stauber": "Q55955746",
    "pete stauber": "Q55955746",
}

SECTOR_BUCKETS = {
    "Financial Services": {"finance", "housing_real_estate"},
    "Healthcare": {"healthcare"},
    "Energy": {"energy_resources"},
    "Utilities": {"energy_resources"},
    "Basic Materials": {"energy_resources", "agriculture"},
    "Industrials": {"defense_industrials", "transportation"},
    "Technology": {"technology_communications"},
    "Communication Services": {"technology_communications"},
    "Consumer Defensive": {"agriculture", "consumer"},
    "Consumer Cyclical": {"consumer", "transportation"},
    "Real Estate": {"housing_real_estate"},
}


def normalize_chamber(value: object) -> str:
    text = str(value or "").strip().lower()
    if text == "house":
        return "House"
    if text == "senate":
        return "Senate"
    return str(value or "").strip()


def normalize_ticker(value: object) -> str:
    return str(value or "").strip().upper()


def manual_ids_for_name(name: object) -> list[str]:
    ids: list[str] = []
    overrides = {**MANUAL_WIKIDATA_OVERRIDES, **EXTRA_WIKIDATA_OVERRIDES}
    for key in name_variants(str(name or "")):
        wikidata_id = overrides.get(key)
        if wikidata_id and wikidata_id not in ids:
            ids.append(wikidata_id)
    return ids


def committee_buckets(position: object, original: object, policy_area: object) -> frozenset[str]:
    text = " ".join(str(value or "").upper() for value in (position, original, policy_area))
    buckets: set[str] = set()

    if any(term in text for term in ("BANKING", "FINANC", "WAYS AND MEANS", "TAX")):
        buckets.add("finance")
    if any(term in text for term in ("HOUSING", "URBAN AFFAIRS")):
        buckets.add("housing_real_estate")
    if any(term in text for term in ("HEALTH", "VETERANS", "MEDICARE", "MEDICAID")):
        buckets.add("healthcare")
    if any(term in text for term in ("ENERGY", "NATURAL RESOURCES", "ENVIRONMENT", "PUBLIC WORKS")):
        buckets.add("energy_resources")
    if any(term in text for term in ("ARMED SERVICES", "HOMELAND SECURITY", "INTELLIGENCE")):
        buckets.add("defense_industrials")
    if any(term in text for term in ("TRANSPORTATION", "INFRASTRUCTURE", "COMMERCE, SCIENCE")):
        buckets.add("transportation")
    if any(term in text for term in ("SCIENCE", "SPACE", "TECHNOLOGY", "COMMUNICATION")):
        buckets.add("technology_communications")
    if "JUDICIARY" in text:
        buckets.add("legal_regulatory")
    if "AGRICULTURE" in text:
        buckets.add("agriculture")
    if any(term in text for term in ("SMALL BUSINESS", "EDUCATION", "LABOR")):
        buckets.add("consumer")

    return frozenset(buckets)


def load_security_sectors(conn: sqlite3.Connection) -> tuple[dict[int, str], dict[str, str]]:
    rows = conn.execute(
        """
        SELECT id, ticker_primary, ticker_reported, yahoo_sector
        FROM securities
        WHERE yahoo_sector IS NOT NULL
          AND TRIM(yahoo_sector) != ''
        """
    ).fetchall()
    by_id: dict[int, str] = {}
    by_ticker: dict[str, str] = {}
    for security_id, ticker_primary, ticker_reported, sector in rows:
        by_id[int(security_id)] = str(sector)
        for ticker in (ticker_primary, ticker_reported):
            key = normalize_ticker(ticker)
            if key and key not in by_ticker:
                by_ticker[key] = str(sector)
                by_ticker.setdefault(key.replace(".", "-"), str(sector))
                by_ticker.setdefault(key.replace("-", "."), str(sector))
    return by_id, by_ticker


@lru_cache(maxsize=2)
def load_committee_indexes(committee_csv: str = DEFAULT_COMMITTEE_CSV) -> tuple[dict[tuple[str, str], list[dict]], dict[tuple[str, str], list[dict]]]:
    path = Path(committee_csv)
    committee = pd.read_csv(path, parse_dates=["start_date", "end_date"], low_memory=False)
    by_key: dict[tuple[str, str], list[dict]] = {}
    by_id: dict[tuple[str, str], list[dict]] = {}

    for row in committee.itertuples(index=False):
        buckets = committee_buckets(row.position_english, row.position_original, row.policy_area)
        record = {
            "source_row_id": row.source_row_id,
            "wikidata_id": str(row.wikidata_id or "").strip(),
            "chamber": normalize_chamber(row.chamber),
            "start_date": pd.Timestamp(row.start_date),
            "end_date": pd.Timestamp(row.end_date),
            "committee_id": str(row.committee_id or ""),
            "position_english": str(row.position_english or ""),
            "buckets": buckets,
        }
        if record["wikidata_id"]:
            by_id.setdefault((record["chamber"], record["wikidata_id"]), []).append(record)
        for key in name_variants(row.name) | name_variants(row.name_ascii):
            by_key.setdefault((record["chamber"], key), []).append(record)
    return by_key, by_id


def active_memberships_for_row(row: pd.Series, by_key: dict, by_id: dict) -> list[dict]:
    traded_date = pd.to_datetime(row.get("traded_date"), errors="coerce")
    if pd.isna(traded_date):
        return []

    chamber = normalize_chamber(row.get("chamber"))
    candidates = []
    for wikidata_id in manual_ids_for_name(row.get("name")):
        candidates.extend(by_id.get((chamber, wikidata_id), []))
    for key in name_variants(row.get("name")):
        candidates.extend(by_key.get((chamber, key), []))

    active = []
    seen = set()
    for candidate in candidates:
        if candidate["start_date"] <= traded_date <= candidate["end_date"]:
            dedupe_key = (
                candidate["source_row_id"],
                candidate["committee_id"],
                candidate["start_date"],
                candidate["end_date"],
            )
            if dedupe_key not in seen:
                active.append(candidate)
                seen.add(dedupe_key)
    return active


def sector_for_row(row: pd.Series, by_id: dict[int, str], by_ticker: dict[str, str]) -> str:
    security_id = pd.to_numeric(row.get("security_id"), errors="coerce")
    if pd.notna(security_id):
        sector = by_id.get(int(security_id))
        if sector:
            return sector
    ticker = normalize_ticker(row.get("ticker_normalized") or row.get("ticker"))
    return by_ticker.get(ticker, "")


def enrich_committee_sector_features(
    frame: pd.DataFrame,
    *,
    db_path: str = "data/ptr.db",
    committee_csv: str = DEFAULT_COMMITTEE_CSV,
) -> pd.DataFrame:
    data = frame.copy()
    if data.empty:
        return data

    conn = sqlite3.connect(db_path)
    sector_by_id, sector_by_ticker = load_security_sectors(conn)
    conn.close()
    committee_by_key, committee_by_id = load_committee_indexes(committee_csv)

    rows = []
    for _, row in data.iterrows():
        sector = sector_for_row(row, sector_by_id, sector_by_ticker)
        active = active_memberships_for_row(row, committee_by_key, committee_by_id)
        active_buckets = set().union(*(member["buckets"] for member in active)) if active else set()
        sector_buckets = SECTOR_BUCKETS.get(sector, set())
        matching_members = [
            member for member in active if member["buckets"] and member["buckets"].intersection(sector_buckets)
        ]
        match_count = len(matching_members)
        if match_count >= 2:
            level = "strong"
        elif match_count == 1:
            level = "partial"
        else:
            level = "none"
        rows.append(
            {
                "security_yahoo_sector": sector,
                "active_committee_count_trade_date": len(active),
                "active_committee_bucket_count_trade_date": len(active_buckets),
                "committee_sector_match_count": match_count,
                "has_committee_sector_match": 1 if match_count > 0 else 0,
                "committee_sector_match_level": level,
            }
        )

    features = pd.DataFrame(rows, index=data.index)
    for col in features.columns:
        data[col] = features[col]
    return data
