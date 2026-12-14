import argparse
import re
import sqlite3
from difflib import SequenceMatcher
from pathlib import Path

import pandas as pd


DEFAULT_START = "2015-01-01"
DEFAULT_END = "2019-01-03"


TITLE_WORDS = {
    "hon",
    "rep",
    "sen",
    "mr",
    "mrs",
    "ms",
    "dr",
    "representative",
    "senator",
}
SUFFIX_WORDS = {
    "jr",
    "sr",
    "ii",
    "iii",
    "iv",
    "v",
}
MANUAL_WIKIDATA_OVERRIDES = {
    "capito shelley moore": "Q459618",
    "shelley moore capito": "Q459618",
    "thomas macarthur": "Q18631218",
    "josh gottheimer": "Q6288908",
    "pat toomey": "Q971308",
    "toomey pat": "Q971308",
    "bradley schneider": "Q2923426",
    "nancy pelosi": "Q170581",
    "flake jeffry": "Q929581",
    "jeffry flake": "Q929581",
    "mcconnell mitchell": "Q355522",
    "mitchell mcconnell": "Q355522",
    "david trott": "Q16982345",
    "corker robert": "Q331719",
    "robert corker": "Q331719",
    "blum leland rodney": "Q18684853",
    "blum rodney": "Q18684853",
    "rodney blum": "Q18684853",
    "rodney leland blum": "Q18684853",
    "jackie speier": "Q218544",
    "cindy axne": "Q58324150",
    "axne cindy": "Q58324150",
    "richard allen": "Q18683976",
    "allen richard": "Q18683976",
    "christopher jacobs": "Q5112625",
    "chris jacobs": "Q5112625",
    "marjorie greene": "Q98380406",
    "marjorie taylor greene": "Q98380406",
    "patrick fallon": "Q16196923",
    "pat fallon": "Q16196923",
    "nicholas taylor": "Q7913689",
    "nicholas van taylor": "Q7913689",
    "van taylor": "Q7913689",
    "daniel crenshaw": "Q58301995",
    "dan crenshaw": "Q58301995",
    "elizabeth fletcher": "Q58324313",
    "lizzie fletcher": "Q58324313",
    "michael garcia": "Q94236068",
    "mike garcia": "Q94236068",
    "james banks": "Q16146788",
    "jim banks": "Q16146788",
    "james french hill": "Q18631366",
    "james hill": "Q18631366",
    "french hill": "Q18631366",
    "peter meijer": "Q96419165",
    "aston mceachin": "Q4647699",
    "aston donald mceachin": "Q4647699",
    "donald mceachin": "Q4647699",
    "ashley arenholz": "Q60713905",
    "ashley hinson arenholz": "Q60713905",
    "ashley hinson": "Q60713905",
    "christopher coons": "Q923242",
    "chris coons": "Q923242",
    "coons chris": "Q923242",
    "rob bresnahan": "Q130963821",
    "robert bresnahan": "Q130963821",
    "robert bresnahan jr": "Q130963821",
    "valerie hoyle": "Q7909103",
    "val hoyle": "Q7909103",
    "peter allen stauber": "Q55955746",
    "pete stauber": "Q55955746",
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Audit manual identity matching between trading politicians and committee memberships."
    )
    parser.add_argument("--db-path", default="data/ptr.db")
    parser.add_argument("--committee-csv", default="data/processed/committee_memberships_us.csv")
    parser.add_argument("--start-date", default=DEFAULT_START)
    parser.add_argument("--end-date", default=DEFAULT_END)
    parser.add_argument("--output-dir", default="data/processed")
    return parser


def clean_tokens(value: str) -> list[str]:
    text = str(value or "").lower()
    text = re.sub(r"\([^)]*\)", " ", text)
    text = text.replace("&", " and ")
    text = re.sub(r"[^a-z, ]+", " ", text)
    tokens = []
    for token in text.replace(",", " ").split():
        if token in TITLE_WORDS or token in SUFFIX_WORDS:
            continue
        if len(token) == 1:
            continue
        tokens.append(token)
    return tokens


def canonical_name(value: str) -> str:
    return " ".join(clean_tokens(value))


def sorted_name_key(value: str) -> str:
    return " ".join(sorted(clean_tokens(value)))


def name_variants(value: str) -> set[str]:
    raw = str(value or "").strip()
    variants = {canonical_name(raw), sorted_name_key(raw)}
    if "," in raw:
        left, right = raw.split(",", 1)
        variants.add(canonical_name(f"{right} {left}"))
        variants.add(sorted_name_key(f"{right} {left}"))
    tokens = clean_tokens(raw)
    if len(tokens) >= 2:
        variants.add(f"{tokens[0]} {tokens[-1]}")
        variants.add(" ".join(sorted([tokens[0], tokens[-1]])))
    return {variant for variant in variants if variant}


def overlap(start_a: pd.Timestamp, end_a: pd.Timestamp, start_b: pd.Timestamp, end_b: pd.Timestamp) -> bool:
    return start_a <= end_b and start_b <= end_a


def join_unique(values: pd.Series) -> str:
    clean = sorted({str(value) for value in values.dropna() if str(value).strip()})
    return " | ".join(clean)


def committee_people(committee: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    active = committee[(committee["start_date"] <= end) & (committee["end_date"] >= start)].copy()
    grouped = (
        active.groupby(["wikidata_id", "chamber", "name", "name_ascii"], dropna=False)
        .agg(
            committee_start=("start_date", "min"),
            committee_end=("end_date", "max"),
            committee_count=("position_english", "nunique"),
            committees=("position_english", join_unique),
            policy_areas=("policy_area", join_unique),
            roles=("role_english", join_unique),
            party_short=("party_short", join_unique),
            congresses=("leg_term_ind", join_unique),
        )
        .reset_index()
        .sort_values(["chamber", "name"])
    )
    grouped["match_keys"] = grouped.apply(
        lambda row: " | ".join(sorted(name_variants(row["name"]) | name_variants(row["name_ascii"]))),
        axis=1,
    )
    return grouped


def load_trade_people(conn: sqlite3.Connection, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    query = """
        SELECT
            chamber,
            name,
            state,
            district,
            COUNT(*) AS trade_rows,
            MIN(filed_date) AS first_filed,
            MAX(filed_date) AS last_filed
        FROM ml_baseline_events
        WHERE filed_date BETWEEN ? AND ?
        GROUP BY chamber, name, state, district
        ORDER BY trade_rows DESC, chamber, name
    """
    trades = pd.read_sql_query(query, conn, params=(start.date().isoformat(), end.date().isoformat()))
    trades["first_filed"] = pd.to_datetime(trades["first_filed"])
    trades["last_filed"] = pd.to_datetime(trades["last_filed"])
    trades["match_keys"] = trades["name"].map(lambda value: " | ".join(sorted(name_variants(value))))
    return trades


def build_committee_index(people: pd.DataFrame) -> dict[tuple[str, str], list[dict[str, object]]]:
    index: dict[tuple[str, str], list[dict[str, object]]] = {}
    for row in people.to_dict("records"):
        for key in str(row["match_keys"]).split(" | "):
            if not key:
                continue
            index.setdefault((row["chamber"], key), []).append(row)
    return index


def build_committee_id_index(people: pd.DataFrame) -> dict[tuple[str, str], list[dict[str, object]]]:
    index: dict[tuple[str, str], list[dict[str, object]]] = {}
    for row in people.to_dict("records"):
        wikidata_id = str(row["wikidata_id"]).strip()
        if wikidata_id:
            index.setdefault((row["chamber"], wikidata_id), []).append(row)
    return index


def manual_wikidata_ids(match_keys: set[str]) -> list[str]:
    ids = []
    for key in sorted(match_keys):
        wikidata_id = MANUAL_WIKIDATA_OVERRIDES.get(key)
        if wikidata_id and wikidata_id not in ids:
            ids.append(wikidata_id)
    return ids


def candidate_suggestions(trade_row: pd.Series, people: pd.DataFrame, limit: int = 8) -> str:
    same_chamber = people[people["chamber"] == trade_row["chamber"]].copy()
    if same_chamber.empty:
        return ""
    trade_key = canonical_name(trade_row["name"])
    suggestions = []
    for row in same_chamber.itertuples(index=False):
        score = max(
            SequenceMatcher(None, trade_key, canonical_name(row.name)).ratio(),
            SequenceMatcher(None, sorted_name_key(trade_key), sorted_name_key(row.name)).ratio(),
        )
        if score >= 0.55:
            suggestions.append((score, row.name, row.wikidata_id, row.committees))
    suggestions.sort(reverse=True, key=lambda item: item[0])
    return " || ".join(
        f"{name} [{wikidata_id}] score={score:.2f}; {committees[:120]}"
        for score, name, wikidata_id, committees in suggestions[:limit]
    )


def audit_matches(trades: pd.DataFrame, people: pd.DataFrame) -> pd.DataFrame:
    index = build_committee_index(people)
    id_index = build_committee_id_index(people)
    rows = []
    for trade_row in trades.itertuples(index=False):
        keys = set(str(trade_row.match_keys).split(" | "))
        matches = []
        for key in keys:
            for candidate in index.get((trade_row.chamber, key), []):
                if overlap(
                    trade_row.first_filed,
                    trade_row.last_filed,
                    pd.Timestamp(candidate["committee_start"]),
                    pd.Timestamp(candidate["committee_end"]),
                ):
                    matches.append(candidate)
        for wikidata_id in manual_wikidata_ids(keys):
            for candidate in id_index.get((trade_row.chamber, wikidata_id), []):
                if overlap(
                    trade_row.first_filed,
                    trade_row.last_filed,
                    pd.Timestamp(candidate["committee_start"]),
                    pd.Timestamp(candidate["committee_end"]),
                ):
                    matches.append(candidate)
        unique = {match["wikidata_id"]: match for match in matches}
        match_values = list(unique.values())
        rows.append(
            {
                "trade_name": trade_row.name,
                "chamber": trade_row.chamber,
                "state": trade_row.state,
                "district": trade_row.district,
                "trade_rows": trade_row.trade_rows,
                "first_filed": trade_row.first_filed.date().isoformat(),
                "last_filed": trade_row.last_filed.date().isoformat(),
                "trade_match_keys": trade_row.match_keys,
                "auto_match_count": len(match_values),
                "auto_match_status": "matched" if len(match_values) == 1 else "ambiguous" if len(match_values) > 1 else "missing",
                "matched_wikidata_ids": " | ".join(str(match["wikidata_id"]) for match in match_values),
                "matched_committee_names": " | ".join(str(match["name"]) for match in match_values),
                "matched_committees": " || ".join(str(match["committees"]) for match in match_values),
                "suggested_candidates": ""
                if match_values
                else candidate_suggestions(pd.Series(trade_row._asdict()), people),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    args = build_parser().parse_args()
    start = pd.Timestamp(args.start_date)
    end = pd.Timestamp(args.end_date)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    committee = pd.read_csv(args.committee_csv, parse_dates=["start_date", "end_date"], low_memory=False)
    people = committee_people(committee, start, end)

    conn = sqlite3.connect(args.db_path)
    trades = load_trade_people(conn, start, end)
    conn.close()

    audit = audit_matches(trades, people)
    missing = audit[audit["auto_match_status"] != "matched"].copy()

    suffix = f"{start.year}_{end.year}"
    people_path = output_dir / f"committee_politicians_us_{suffix}.csv"
    audit_path = output_dir / f"trade_politician_committee_match_audit_{suffix}.csv"
    missing_path = output_dir / f"trade_politicians_missing_committee_match_{suffix}.csv"

    people.to_csv(people_path, index=False)
    audit.to_csv(audit_path, index=False)
    missing.to_csv(missing_path, index=False)

    print(
        {
            "period_start": start.date().isoformat(),
            "period_end": end.date().isoformat(),
            "committee_politicians": len(people),
            "trade_politicians": len(audit),
            "matched": int((audit["auto_match_status"] == "matched").sum()),
            "missing_or_ambiguous": len(missing),
            "people_csv": str(people_path),
            "audit_csv": str(audit_path),
            "missing_csv": str(missing_path),
        }
    )


if __name__ == "__main__":
    main()
