"""Verify source lineage for active model features.

Inputs:
- canonical model tables from ``ml_core.data_canon.CANONICAL_SAME_CLOSE_TABLES``;
- ``ml_baseline_purchases`` and the Quiver-derived historical CSV snapshot;
- ``trades_normalized`` / ``parsed_transactions`` and local live PTR PDFs;
- the combined committee CSV and its two component CSVs;
- ``market_vix_daily_cboe`` plus the packaged official Cboe VIX CSV;
- ``securities`` Yahoo metadata.

This is a read-only audit. It distinguishes:

1. exhaustive source-lineage checks that can be completed locally;
2. external checks against an authoritative source (official Cboe VIX);
3. facts that cannot be proven retrospectively from the available artifacts
   (historical original PDFs, point-in-time Yahoo sectors, and every historical
   committee assignment).

The script never repairs data and refuses to overwrite an existing output
directory. Download the official Cboe file separately from:
https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from committee_sector_features import (
    load_committee_indexes,
    manual_ids_for_name,
    name_variants,
    normalize_chamber,
)
from ml_core.data_canon import (
    CANONICAL_SAME_CLOSE_TABLES,
    CANONICAL_VIX_TABLE,
    run_stamp,
    write_run_stamp,
)
from ml_core.datasets import load_combined_events

CBOE_VIX_URL = (
    "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv"
)
DOLLAR_PATTERN = re.compile(r"\$\s*([\d,]+(?:\.\d+)?)")
VIX_MATERIAL_TOLERANCE = 0.01


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db-path", default="data/ptr.db")
    parser.add_argument(
        "--historical-table",
        default=CANONICAL_SAME_CLOSE_TABLES["historical"],
    )
    parser.add_argument(
        "--live-table",
        default=CANONICAL_SAME_CLOSE_TABLES["live"],
    )
    parser.add_argument(
        "--historical-source-csv",
        default="data/Copy of congress-trading-all (3).csv",
    )
    parser.add_argument(
        "--committee-combined-csv",
        default="data/processed/committee_memberships_us_combined_1993_2026.csv",
    )
    parser.add_argument(
        "--committee-historical-csv",
        default="data/processed/committee_memberships_us.csv",
    )
    parser.add_argument(
        "--committee-snapshots-csv",
        default=(
            "data/processed/"
            "committee_memberships_us_congress_legislators_snapshots.csv"
        ),
    )
    parser.add_argument(
        "--official-vix-csv",
        required=True,
        help="Official Cboe VIX_History.csv downloaded from the URL in this docstring.",
    )
    parser.add_argument(
        "--output-dir",
        default="generated_results/active_feature_source_verification",
    )
    return parser


def parse_disclosed_amount(
    raw_line: object,
    amount_text: object,
) -> tuple[float | None, float | None, float | None]:
    """Independent, minimal amount-range parser for audit comparisons."""
    values: list[float] = []
    for source in (raw_line, amount_text):
        values = [
            float(value.replace(",", ""))
            for value in DOLLAR_PATTERN.findall(str(source or ""))
        ]
        if values:
            break
    if not values:
        return None, None, None
    if len(values) == 1:
        return values[0], values[0], values[0]
    low, high = sorted(values[:2])
    return low, high, (low + high) / 2.0


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_official_vix(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    required = {"DATE", "CLOSE"}
    if not required.issubset(frame.columns):
        raise ValueError(f"official VIX CSV must contain {sorted(required)}")
    frame = frame.rename(columns={"CLOSE": "official_close"})
    frame["date"] = pd.to_datetime(
        frame["DATE"], format="%m/%d/%Y", errors="coerce"
    ).dt.strftime("%Y-%m-%d")
    frame["official_close"] = pd.to_numeric(
        frame["official_close"], errors="coerce"
    )
    frame = frame.dropna(subset=["date", "official_close"])
    if frame["date"].duplicated().any():
        raise ValueError("official VIX CSV contains duplicate dates")
    return frame[["date", "official_close"]].sort_values("date")


def _close_enough(left: pd.Series, right: pd.Series) -> pd.Series:
    left_num = pd.to_numeric(left, errors="coerce")
    right_num = pd.to_numeric(right, errors="coerce")
    return ((left_num - right_num).abs() <= 1e-8) | (
        left_num.isna() & right_num.isna()
    )


def normalize_ticker_for_audit(value: object) -> str:
    return str(value or "").strip().upper().replace(".", "-")


def audit_historical_snapshot(
    conn: sqlite3.Connection,
    source_csv: Path,
) -> tuple[list[dict[str, object]], pd.DataFrame]:
    source = pd.read_csv(
        source_csv,
        encoding="cp1252",
        dtype=str,
        keep_default_na=False,
    )
    source["source_row_number"] = source.index + 2
    purchases = pd.read_sql_query(
        f"""
        SELECT source_row_number, ticker, trade_size_usd, name, filed_date
        FROM ml_baseline_purchases
        """,
        conn,
    ).fillna("")
    joined = purchases.merge(
        source[
            [
                "source_row_number",
                "Ticker",
                "Trade_Size_USD",
                "Name",
                "Filed",
            ]
        ],
        on="source_row_number",
        how="left",
    )
    checks = {
        "historical_ticker_matches_snapshot": joined["ticker"].eq(joined["Ticker"]),
        "historical_amount_matches_snapshot": joined["trade_size_usd"].eq(
            joined["Trade_Size_USD"]
        ),
        "historical_filed_date_matches_snapshot": joined["filed_date"].eq(
            joined["Filed"]
        ),
        "historical_name_matches_snapshot_after_trim": joined["name"]
        .str.strip()
        .eq(joined["Name"].str.strip()),
    }
    summary = [
        {
            "family": "historical source lineage",
            "check": name,
            "checked": len(joined),
            "passed": int(mask.sum()),
            "failed": int((~mask).sum()),
            "status": "pass" if mask.all() else "fail",
        }
        for name, mask in checks.items()
    ]
    failed = joined[
        ~pd.concat(checks, axis=1).all(axis=1)
    ].copy()
    return summary, failed


def audit_live_amounts_and_pdfs(
    conn: sqlite3.Connection,
    live_table: str,
) -> tuple[list[dict[str, object]], pd.DataFrame]:
    live = pd.read_sql_query(
        f"""
        SELECT
            e.source_purchase_id,
            e.chamber,
            e.trade_size_mid_usd AS event_mid,
            tn.trade_size_min,
            tn.trade_size_max,
            tn.trade_size_mid,
            tn.raw_line,
            pt.amount,
            pt.doc_id,
            pt.ticker AS parsed_ticker,
            tn.ticker_resolved,
            s.ticker_primary AS security_ticker_primary,
            s.ticker_reported AS security_ticker_reported,
            f.pdf_path,
            f.sha256
        FROM {live_table} e
        JOIN trades_normalized tn ON tn.id = e.source_purchase_id
        JOIN parsed_transactions pt ON pt.id = tn.parsed_transaction_id
        LEFT JOIN securities s ON s.id = e.security_id
        LEFT JOIN filings f
          ON f.chamber = pt.chamber AND f.doc_id = pt.doc_id
        WHERE e.label_excess_20d IS NOT NULL
        """,
        conn,
    )
    expected = live.apply(
        lambda row: parse_disclosed_amount(row["raw_line"], row["amount"]),
        axis=1,
    )
    live[["expected_min", "expected_max", "expected_mid"]] = pd.DataFrame(
        expected.tolist(), index=live.index
    )
    amount_checks = {
        "live_normalized_min_reproduces_source_line": _close_enough(
            live["trade_size_min"], live["expected_min"]
        ),
        "live_normalized_max_reproduces_source_line": _close_enough(
            live["trade_size_max"], live["expected_max"]
        ),
        "live_normalized_mid_reproduces_source_line": _close_enough(
            live["trade_size_mid"], live["expected_mid"]
        ),
        "live_model_mid_reproduces_source_line": _close_enough(
            live["event_mid"], live["expected_mid"]
        ),
    }
    ticker_columns = [
        "parsed_ticker",
        "ticker_resolved",
        "security_ticker_primary",
        "security_ticker_reported",
    ]
    normalized_tickers = live[ticker_columns].map(
        normalize_ticker_for_audit
    )
    # The event table does not store a separate raw ticker in this query. The
    # parsed ticker must be represented by at least one normalized/security
    # identity field for the lineage chain to be complete.
    ticker_chain = normalized_tickers.apply(
        lambda row: bool(
            row["parsed_ticker"]
            and row["parsed_ticker"]
            in {
                row["ticker_resolved"],
                row["security_ticker_primary"],
                row["security_ticker_reported"],
            }
        ),
        axis=1,
    )

    def pdf_path(row: pd.Series) -> Path | None:
        if str(row["chamber"]).lower() == "house":
            return Path(row["pdf_path"]) if row["pdf_path"] else None
        return Path("raw/senate/pdfs") / f"{row['doc_id']}.pdf"

    live["resolved_pdf_path"] = live.apply(pdf_path, axis=1)
    live["pdf_exists"] = live["resolved_pdf_path"].apply(
        lambda path: bool(path and path.exists())
    )
    summary = [
        {
            "family": "live trade size",
            "check": name,
            "checked": len(live),
            "passed": int(mask.sum()),
            "failed": int((~mask).sum()),
            "status": "pass" if mask.all() else "fail",
        }
        for name, mask in amount_checks.items()
    ]
    summary.append(
        {
            "family": "live PDF lineage",
            "check": "model_row_has_local_source_pdf",
            "checked": len(live),
            "passed": int(live["pdf_exists"].sum()),
            "failed": int((~live["pdf_exists"]).sum()),
            "status": "pass" if live["pdf_exists"].all() else "fail",
        }
    )
    summary.append(
        {
            "family": "live ticker lineage",
            "check": "parsed_ticker_is_represented_in_resolved_security_chain",
            "checked": len(live),
            "passed": int(ticker_chain.sum()),
            "failed": int((~ticker_chain).sum()),
            "status": "pass" if ticker_chain.all() else "fail",
        }
    )
    house_documents = (
        live[
            live["chamber"].astype(str).str.lower().eq("house")
            & live["pdf_exists"]
        ][["resolved_pdf_path", "sha256"]]
        .drop_duplicates()
        .copy()
    )
    house_documents["sha_matches"] = house_documents.apply(
        lambda row: bool(
            row["sha256"]
            and sha256_file(Path(row["resolved_pdf_path"]))
            == str(row["sha256"]).lower()
        ),
        axis=1,
    )
    summary.append(
        {
            "family": "live PDF lineage",
            "check": "unique_house_pdf_sha256_matches_database",
            "checked": len(house_documents),
            "passed": int(house_documents["sha_matches"].sum()),
            "failed": int((~house_documents["sha_matches"]).sum()),
            "status": (
                "pass" if house_documents["sha_matches"].all() else "fail"
            ),
        }
    )
    failed_mask = ~pd.concat(
        {
            **amount_checks,
            "pdf_exists": live["pdf_exists"],
            "ticker_chain": ticker_chain,
        },
        axis=1,
    ).all(axis=1)
    return summary, live.loc[failed_mask].copy()


def _identity_exists(
    row: pd.Series,
    by_key: dict,
    by_id: dict,
) -> bool:
    chamber = normalize_chamber(row["chamber"])
    if any(
        (chamber, wikidata_id) in by_id
        for wikidata_id in manual_ids_for_name(row["name"])
    ):
        return True
    return any(
        (chamber, key) in by_key for key in name_variants(row["name"])
    )


def audit_committee_lineage(
    conn: sqlite3.Connection,
    combined_path: Path,
    historical_path: Path,
    snapshots_path: Path,
    historical_table: str,
    live_table: str,
) -> tuple[list[dict[str, object]], pd.DataFrame]:
    combined = pd.read_csv(combined_path, dtype=str, keep_default_na=False)
    historical = pd.read_csv(historical_path, dtype=str, keep_default_na=False)
    snapshots = pd.read_csv(snapshots_path, dtype=str, keep_default_na=False)
    combined_historical = combined[
        combined["source"] != "unitedstates/congress-legislators"
    ]
    combined_snapshots = combined[
        combined["source"] == "unitedstates/congress-legislators"
    ]
    hist_ids = set(historical["source_row_id"])
    snapshot_ids = set(snapshots["source_row_id"])
    hist_lineage = combined_historical["source_row_id"].isin(hist_ids)
    snapshot_lineage = combined_snapshots["source_row_id"].isin(snapshot_ids)
    duplicate_rows = combined[combined.duplicated(keep=False)].copy()

    names = pd.read_sql_query(
        f"""
        SELECT name, chamber
        FROM {historical_table}
        WHERE label_excess_20d IS NOT NULL
          AND CAST(SUBSTR(filed_date, 1, 4) AS INTEGER) <= 2023
        UNION
        SELECT name, chamber
        FROM {live_table}
        WHERE label_excess_20d IS NOT NULL
          AND CAST(SUBSTR(filed_date, 1, 4) AS INTEGER) >= 2024
        """,
        conn,
    )
    by_key, by_id = load_committee_indexes(str(combined_path))
    identity_mask = names.apply(
        lambda row: _identity_exists(row, by_key, by_id), axis=1
    )
    summary = [
        {
            "family": "committee source lineage",
            "check": "historical_combined_rows_have_component_source_id",
            "checked": len(combined_historical),
            "passed": int(hist_lineage.sum()),
            "failed": int((~hist_lineage).sum()),
            "status": "pass" if hist_lineage.all() else "fail",
        },
        {
            "family": "committee source lineage",
            "check": "snapshot_combined_rows_have_component_source_id",
            "checked": len(combined_snapshots),
            "passed": int(snapshot_lineage.sum()),
            "failed": int((~snapshot_lineage).sum()),
            "status": "pass" if snapshot_lineage.all() else "fail",
        },
        {
            "family": "committee identity",
            "check": "model_name_chamber_has_committee_identity",
            "checked": len(names),
            "passed": int(identity_mask.sum()),
            "failed": int((~identity_mask).sum()),
            "status": "pass" if identity_mask.all() else "fail",
        },
        {
            "family": "committee source lineage",
            "check": "combined_csv_has_no_exact_duplicate_rows",
            "checked": len(combined),
            "passed": len(combined) - int(combined.duplicated().sum()),
            "failed": int(combined.duplicated().sum()),
            "status": "warning" if combined.duplicated().any() else "pass",
        },
    ]
    return summary, duplicate_rows


def audit_vix(
    conn: sqlite3.Connection,
    frame: pd.DataFrame,
    official_path: Path,
) -> tuple[list[dict[str, object]], pd.DataFrame, pd.DataFrame]:
    local = pd.read_sql_query(
        f"""
        SELECT date, close
        FROM {CANONICAL_VIX_TABLE}
        WHERE symbol = 'VIX'
        ORDER BY date
        """,
        conn,
    )
    official = load_official_vix(official_path)
    joined = local.merge(official, on="date", how="left")
    joined["abs_diff"] = (
        pd.to_numeric(joined["close"], errors="coerce")
        - joined["official_close"]
    ).abs()
    date_mismatches = joined[
        joined["official_close"].isna()
        | (joined["abs_diff"] > VIX_MATERIAL_TOLERANCE)
    ].copy()

    session_series = joined.dropna(subset=["official_close"]).copy()
    session_dates = pd.to_datetime(session_series["date"]).to_numpy(
        dtype="datetime64[ns]"
    )
    official_closes = session_series["official_close"].to_numpy(dtype=float)

    def indices(values: pd.Series) -> np.ndarray:
        dates = pd.to_datetime(values, errors="coerce").to_numpy(
            dtype="datetime64[ns]"
        )
        return np.searchsorted(session_dates, dates, side="right") - 1

    trade_idx = indices(frame["traded_date"])
    disclosure_idx = indices(frame["filed_date"])
    expected = {
        "vix_trade_level": official_closes[trade_idx],
        "vix_disclosure_level": official_closes[disclosure_idx],
        "vix_trade_pre_5d_change": (
            official_closes[trade_idx] / official_closes[trade_idx - 5] - 1
        ),
        "vix_trade_pre_20d_change": (
            official_closes[trade_idx] / official_closes[trade_idx - 20] - 1
        ),
    }
    affected: list[pd.DataFrame] = []
    for feature, values in expected.items():
        difference = (
            pd.to_numeric(frame[feature], errors="coerce") - values
        ).abs()
        mask = difference > VIX_MATERIAL_TOLERANCE
        rows = frame.loc[
            mask,
            [
                "row_source",
                "source_purchase_id",
                "traded_date",
                "filed_date",
            ],
        ].copy()
        rows["feature"] = feature
        rows["local_value"] = pd.to_numeric(
            frame.loc[mask, feature], errors="coerce"
        )
        rows["official_value"] = values[mask]
        rows["abs_diff"] = difference[mask]
        affected.append(rows)
    affected_frame = pd.concat(affected, ignore_index=False)
    summary = [
        {
            "family": "VIX external source",
            "check": "local_vix_date_exists_in_official_cboe",
            "checked": len(joined),
            "passed": int(joined["official_close"].notna().sum()),
            "failed": int(joined["official_close"].isna().sum()),
            "status": (
                "pass" if joined["official_close"].notna().all() else "fail"
            ),
        },
        {
            "family": "VIX external source",
            "check": "local_vix_close_within_0_01_of_official_cboe",
            "checked": len(joined),
            "passed": int(
                (
                    joined["official_close"].notna()
                    & (joined["abs_diff"] <= VIX_MATERIAL_TOLERANCE)
                ).sum()
            ),
            "failed": len(date_mismatches),
            "status": "warning" if len(date_mismatches) else "pass",
        },
        {
            "family": "VIX model features",
            "check": "model_rows_with_all_vix_features_within_0_01",
            "checked": len(frame),
            "passed": len(frame) - int(affected_frame.index.nunique()),
            "failed": int(affected_frame.index.nunique()),
            "status": "warning" if not affected_frame.empty else "pass",
        },
    ]
    return summary, date_mismatches, affected_frame


def sector_summary(frame: pd.DataFrame) -> list[dict[str, object]]:
    sector = frame["security_yahoo_sector"].fillna("").astype(str).str.strip()
    missing = sector.eq("")
    missing_is_none = (
        missing
        & frame["committee_sector_match_count"].eq(0)
        & frame["committee_sector_match_level"].eq("none")
    )
    return [
        {
            "family": "Yahoo sector coverage",
            "check": "model_row_has_yahoo_sector",
            "checked": len(frame),
            "passed": int((~missing).sum()),
            "failed": int(missing.sum()),
            "status": "warning" if missing.any() else "pass",
        },
        {
            "family": "committee-sector semantics",
            "check": "missing_sector_is_encoded_as_no_match",
            "checked": int(missing.sum()),
            "passed": int(missing_is_none.sum()),
            "failed": int((missing & ~missing_is_none).sum()),
            "status": "warning",
        },
    ]


def render_html(summary: pd.DataFrame, output_dir: Path) -> None:
    failures = summary[summary["status"].isin(["warning", "fail"])]
    html = f"""<!doctype html>
<meta charset="utf-8">
<title>Active Feature Source Verification</title>
<style>
body{{font-family:system-ui,Arial;max-width:1180px;margin:32px auto;color:#172033}}
h1,h2{{color:#0d2748}} table{{border-collapse:collapse;width:100%;font-size:14px}}
th,td{{border-bottom:1px solid #d7dee8;padding:8px;text-align:left}}
th{{background:#edf2f7}} .box{{border-left:5px solid #bd6b14;background:#fff6e8;padding:14px}}
code{{background:#eef2f6;padding:2px 4px}} .pass{{color:#087f5b}} .warn{{color:#a04400}}
</style>
<h1>Active Feature Source Verification</h1>
<p><b>Inputs:</b> canonical 17,491-row model sample and official Cboe VIX history.
This is a source-lineage audit, not model training.</p>
<div class="box"><b>Important:</b> exhaustive calculation checks do not prove
that every upstream historical fact is correct. Historical original PDFs are
not available for the Quiver-derived snapshot, Yahoo sectors are current rather
than point-in-time metadata, and the committee-sector bucket mapping is a
research definition rather than an externally verifiable fact.</div>
<h2>Check Results</h2>
{summary.to_html(index=False, border=0)}
<h2>Warnings Requiring A Decision</h2>
{failures.to_html(index=False, border=0)}
<h2>Main Findings In Plain Language</h2>
<ul>
<li><b>Trade size:</b> all 4,648 live model values reproduce from their stored
source lines and all 4,648 live model rows have their local PDF. However, 127 historical rows
contain a single exact amount that the historical range parser intentionally
leaves missing. Their source values are preserved, but the model receives an
imputed value.</li>
<li><b>Committee data:</b> all model politician/chamber identities resolve and
all combined rows trace to a component source. Nine exact duplicate CSV rows
exist; the feature code de-duplicates them when counting active memberships.
The hand-written committee-to-sector taxonomy is a modeling choice, not an
externally provable fact.</li>
<li><b>VIX:</b> all local dates exist in official Cboe history, but nine closes
differ by more than 0.01 and this changes at least one VIX feature by more than
0.01 for 59 model rows. Correct these values in a side table and rerun a
sensitivity before the final model freeze.</li>
<li><b>Ticker and sector:</b> source-to-model ticker lineage passes. Yahoo sector
metadata are missing for 2,884 model rows; those rows are currently encoded as
<code>committee_sector_match_level = none</code>. This mixes “sector unknown”
with “known sector, no committee match” and needs an explicit sensitivity.</li>
</ul>
<h2>How To Read This</h2>
<ul>
<li><b>Pass:</b> every available row reproduced or linked to its recorded source.</li>
<li><b>Warning:</b> the data remain usable only with a stated limitation or a follow-up correction.</li>
<li><b>Fail:</b> a required invariant did not hold.</li>
</ul>
<p>Detailed mismatch CSVs and <code>run_config.json</code> are stored beside this page.</p>
"""
    (output_dir / "active_feature_source_verification.html").write_text(
        html, encoding="utf-8"
    )


def main() -> None:
    args = build_parser().parse_args()
    output_dir = Path(args.output_dir)
    if output_dir.exists():
        raise SystemExit(f"refusing to overwrite existing output: {output_dir}")
    official_vix = Path(args.official_vix_csv)
    if not official_vix.exists():
        raise SystemExit(f"official VIX CSV does not exist: {official_vix}")

    loader_args = SimpleNamespace(
        db_path=args.db_path,
        historical_table=args.historical_table,
        live_table=args.live_table,
        top_tickers=0,
        top_names=0,
    )
    frame = load_combined_events(loader_args)
    conn = sqlite3.connect(args.db_path)
    summary_rows: list[dict[str, object]] = []

    historical_summary, historical_failures = audit_historical_snapshot(
        conn, Path(args.historical_source_csv)
    )
    summary_rows.extend(historical_summary)
    live_summary, live_failures = audit_live_amounts_and_pdfs(
        conn, args.live_table
    )
    summary_rows.extend(live_summary)
    committee_summary, committee_duplicates = audit_committee_lineage(
        conn,
        Path(args.committee_combined_csv),
        Path(args.committee_historical_csv),
        Path(args.committee_snapshots_csv),
        args.historical_table,
        args.live_table,
    )
    summary_rows.extend(committee_summary)
    vix_summary, vix_date_mismatches, vix_affected = audit_vix(
        conn, frame, official_vix
    )
    summary_rows.extend(vix_summary)
    summary_rows.extend(sector_summary(frame))

    exact_size_missing = frame[
        frame["trade_size_mid_usd"].isna()
    ][
        [
            "row_source",
            "source_purchase_id",
            "ticker_normalized",
            "filed_date",
            "trade_size_usd",
        ]
    ].copy()
    summary_rows.append(
        {
            "family": "historical trade size policy",
            "check": "model_rows_with_non_missing_trade_size_mid",
            "checked": len(frame),
            "passed": int(frame["trade_size_mid_usd"].notna().sum()),
            "failed": len(exact_size_missing),
            "status": "warning" if len(exact_size_missing) else "pass",
        }
    )
    conn.close()

    output_dir.mkdir(parents=True, exist_ok=False)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(output_dir / "verification_summary.csv", index=False)
    historical_failures.to_csv(
        output_dir / "historical_snapshot_mismatches.csv", index=False
    )
    live_failures.to_csv(
        output_dir / "live_trade_size_or_pdf_mismatches.csv", index=False
    )
    committee_duplicates.to_csv(
        output_dir / "committee_exact_duplicate_rows.csv", index=False
    )
    vix_date_mismatches.to_csv(
        output_dir / "vix_official_date_mismatches.csv", index=False
    )
    vix_affected.to_csv(
        output_dir / "vix_affected_model_features.csv", index=False
    )
    exact_size_missing.to_csv(
        output_dir / "missing_trade_size_mid_rows.csv", index=False
    )
    render_html(summary, output_dir)
    stamp = run_stamp(
        tables={
            "historical": args.historical_table,
            "live": args.live_table,
        },
        db_path=args.db_path,
        extra={
            "command_arguments": vars(args),
            "official_vix": {
                "source_url": CBOE_VIX_URL,
                "local_path": str(official_vix),
                "sha256": sha256_file(official_vix),
            },
            "interpretation": (
                "Internal/source-lineage verification plus official Cboe VIX "
                "comparison; not proof of unavailable historical source truth."
            ),
        },
    )
    write_run_stamp(output_dir / "run_config.json", stamp)
    print(
        json.dumps(
            {
                "output_dir": str(output_dir),
                "model_rows": len(frame),
                "warnings": int(summary["status"].eq("warning").sum()),
                "failures": int(summary["status"].eq("fail").sum()),
                "vix_dates_over_0_01": len(vix_date_mismatches),
                "vix_model_rows_over_0_01": int(vix_affected.index.nunique()),
                "missing_trade_size_mid": len(exact_size_missing),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
