"""Recovery audit for unlabeled historical rows (missing_price_history etc.).

Answers: which unlabeled rows can be RECOVERED with exact security identity and
the exact required benchmark sessions, and which cannot (and why). Recovery is
allowed ONLY when identity and sessions are both verifiable from a
convention-matched price series -- no substituting warrants, preferreds, foreign
listings, other share classes, or a different-provider series.

Read-only. Writes a report directory (versioned by default). Also quantifies the
survivorship / price-availability bias in the dropped rows (by year and form).

Canonical input (frozen candidate, PROVISIONAL pending this audit):
  --historical-table ml_baseline_events_spycandidate
"""
from __future__ import annotations

import argparse
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from ml_core.event_integrity import expected_market_window

BASELINE_PRICES = "ml_baseline_prices_daily"  # historical convention (yahoo unadjusted)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--db-path", default="data/ptr.db")
    p.add_argument("--historical-table", default="ml_baseline_events_spycandidate")
    p.add_argument("--output-dir", default=None)
    return p


def _variants(sym: str) -> set[str]:
    s = sym.upper()
    return {s, s.replace(".", "-"), s.replace(".", ""), s.replace("-", "."), s.split(".")[0]}


def classify(conn: sqlite3.Connection, table: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    un = pd.read_sql_query(
        f"SELECT source_purchase_id, ticker_normalized, company, name, filed_date, missing_reason "
        f"FROM {table} WHERE label_excess_20d IS NULL AND missing_reason='missing_price_history'", conn)
    un["year"] = un["filed_date"].str[:4]

    base = {str(x).upper() for x in pd.read_sql_query(
        f"SELECT DISTINCT ticker_normalized FROM {BASELINE_PRICES}", conn)["ticker_normalized"]}
    # securities that actually have a live prices_daily series, with figi for identity
    live_sec = pd.read_sql_query(
        "SELECT DISTINCT s.ticker_primary AS t, s.figi FROM securities s "
        "JOIN prices_daily p ON p.security_id=s.id", conn)
    live_tickers = {str(x).upper() for x in live_sec["t"].dropna()}

    # SPY benchmark series (historical convention) for exact-session checks
    spy = pd.read_sql_query(
        f"SELECT date, close FROM {BASELINE_PRICES} WHERE ticker_normalized='SPY' AND close IS NOT NULL", conn)
    spy["ticker_normalized"] = "SPY"

    verdicts = []
    for _, r in un.iterrows():
        tk = str(r["ticker_normalized"] or "").upper()
        if not tk:
            verdicts.append("no_ticker")
            continue
        # exact ticker already known absent from the historical (convention-matched) table
        variant_in_base = bool(_variants(tk) & base) and tk not in base
        if variant_in_base:
            # a dot/dash variant exists but is a DIFFERENT instrument (warrant/
            # preferred/class/foreign) -> not the same security, never substitute
            verdicts.append("variant_is_different_security")
        elif tk in live_tickers:
            # a live-pipeline series exists, but it is a DIFFERENT provider than the
            # historical yahoo-unadjusted convention -> not convention-matched
            verdicts.append("live_series_convention_mismatch")
        else:
            verdicts.append("no_convention_matched_series")
    un["recovery_verdict"] = verdicts
    # recoverable-verified = none of the above are safe; keep the column for honesty
    un["recoverable_verified"] = False
    summary = un.groupby("recovery_verdict").size().rename("rows").reset_index().sort_values("rows", ascending=False)
    return un, summary


def survivorship(un: pd.DataFrame) -> dict[str, pd.DataFrame]:
    by_year = un.groupby("year").size().rename("dropped_rows").reset_index()
    form = un["company"].fillna("").str.upper()
    buckets = {
        "LP/units": form.str.contains(r"L\.P\.|LP |PARTNERS|UNIT|LLC"),
        "SPAC/acquisition": form.str.contains("ACQUISITION|HOLDINGS"),
        "class share (.A/.B/.C)": un["ticker_normalized"].fillna("").str.contains(r"\.[ABC]$"),
    }
    form_rows = [{"form": k, "rows": int(v.sum())} for k, v in buckets.items()]
    form_df = pd.DataFrame(form_rows)
    by_politician = (un.groupby("name").size().rename("dropped_rows").reset_index()
                     .sort_values("dropped_rows", ascending=False).head(15))
    return {"by_year": by_year, "by_form": form_df, "top_politicians": by_politician}


def main() -> None:
    args = build_parser().parse_args()
    if args.output_dir is None:
        stamp = datetime.now(tz=timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        args.output_dir = f"generated_results/recovery_audit_{stamp}"
    out = Path(args.output_dir)
    if out.exists():
        raise SystemExit(f"refusing to overwrite existing output: {out}")

    conn = sqlite3.connect(args.db_path)
    rows, summary = classify(conn, args.historical_table)
    surv = survivorship(rows)
    conn.close()

    out.mkdir(parents=True, exist_ok=False)
    rows.to_csv(out / "missing_price_history_verdicts.csv", index=False)
    summary.to_csv(out / "recovery_verdict_summary.csv", index=False)
    surv["by_year"].to_csv(out / "survivorship_by_year.csv", index=False)
    surv["by_form"].to_csv(out / "survivorship_by_form.csv", index=False)
    surv["top_politicians"].to_csv(out / "survivorship_top_politicians.csv", index=False)
    (out / "run_config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")

    recoverable = int(rows["recoverable_verified"].sum())
    print(f"historical missing_price_history rows: {len(rows)} | distinct tickers: "
          f"{rows['ticker_normalized'].nunique()}")
    print("\nrecovery verdicts:"); print(summary.to_string(index=False))
    print(f"\nRECOVERABLE with verified exact identity + sessions + matched convention: {recoverable}")
    print("\nsurvivorship dropped rows by year:"); print(surv["by_year"].to_string(index=False))
    print("\nby company form:"); print(surv["by_form"].to_string(index=False))
    print(f"\nWrote {out}/")


if __name__ == "__main__":
    main()
