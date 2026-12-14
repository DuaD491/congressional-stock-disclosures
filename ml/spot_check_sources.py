"""External-source spot checks for the frozen thesis inputs.

Samples labeled events and lays each one beside its underlying source records so
a human can confirm the deterministic pipeline did not silently corrupt them.
Two kinds of check:

- AUTOMATED (flagged here): VIX level vs the requested VIX source close on
  the trade date; ticker identity vs the ``securities`` mapping for live rows.
  Market-price closes are already reproduced for EVERY labeled row by the
  integrity audit (``audit_event_rows``), so they are not re-checked here.
- SURFACED for manual review (printed, not auto-judged): the parsed-PDF
  ``raw_line`` / asset for live rows, and the stored Yahoo sector. Yahoo sector
  and PDF text need human/external confirmation; this tool puts the evidence in
  one place so that review is quick.

Read-only. Writes a CSV + HTML sample. Use ``--sample`` and ``--seed`` for a
reproducible draw. Numbers/answers must be quoted from the generated files.
"""
from __future__ import annotations

import argparse
import html
import json
import sqlite3
from pathlib import Path

import pandas as pd

from ml_core.datasets import load_combined_events
from ml_core.data_canon import CANONICAL_VIX_TABLE

VIX_TOLERANCE = 0.05  # absolute VIX points; loose, only catches gross errors


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--db-path", default="data/ptr.db")
    p.add_argument("--historical-table", default="ml_baseline_events_spycandidate")
    p.add_argument("--live-table", default="ml_live_events_spyclean")
    p.add_argument("--vix-table", default=CANONICAL_VIX_TABLE)
    p.add_argument("--sample", type=int, default=40)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--output-dir", default="generated_results/source_spot_checks")
    return p


def _vix_map(conn: sqlite3.Connection, table: str) -> dict[str, float]:
    if not table.replace("_", "").isalnum():
        raise ValueError(f"invalid VIX table name: {table!r}")
    sym = pd.read_sql_query(
        f"SELECT symbol, COUNT(*) n FROM {table} GROUP BY symbol ORDER BY n DESC", conn
    )
    if sym.empty:
        return {}
    top = sym.iloc[0]["symbol"]
    df = pd.read_sql_query(
        f"SELECT date, close FROM {table} WHERE symbol = ? AND close IS NOT NULL", conn, params=(top,)
    )
    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.strftime("%Y-%m-%d")
    return dict(zip(df["date"], pd.to_numeric(df["close"], errors="coerce")))


def _securities_map(conn: sqlite3.Connection) -> pd.DataFrame:
    return pd.read_sql_query(
        "SELECT id, ticker_primary, ticker_reported, yahoo_sector, market_sector FROM securities", conn
    ).set_index("id")


def _sample(frame: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    n = min(n, len(frame))
    return frame.sample(n=n, random_state=seed) if n else frame


def run(conn, args) -> tuple[pd.DataFrame, list[dict]]:
    vix = _vix_map(conn, args.vix_table)
    secs = _securities_map(conn)
    rows: list[dict] = []

    # Sample from the ENRICHED model frame: VIX/history features are added by the
    # loader, not stored in the raw event tables. This spot-checks the values the
    # model actually sees against their sources.
    combined = load_combined_events(args)
    hist = _sample(combined[combined["row_source"] == "historical"], args.sample // 2, args.seed)
    live = _sample(combined[combined["row_source"] == "live_pipeline"], args.sample - args.sample // 2, args.seed + 1)

    # trades_normalized -> parsed_transactions for the live sample (PDF evidence)
    live_ids = tuple(int(x) for x in live["source_purchase_id"].tolist()) or (0,)
    pdf = pd.read_sql_query(
        f"""SELECT tn.id AS spid, pt.raw_line, pt.asset, pt.ticker AS parsed_ticker, pt.purchase_date
            FROM trades_normalized tn LEFT JOIN parsed_transactions pt ON pt.id = tn.parsed_transaction_id
            WHERE tn.id IN ({','.join('?' * len(live_ids))})""",
        conn, params=live_ids,
    ).set_index("spid")

    for source, frame in (("historical", hist), ("live", live)):
        for _, r in frame.iterrows():
            traded = str(pd.to_datetime(r.get("traded_date"), errors="coerce").date()) if pd.notna(r.get("traded_date")) else None
            stored_vix = pd.to_numeric(pd.Series([r.get("vix_trade_level")]), errors="coerce").iloc[0]
            src_vix = vix.get(traded)
            if pd.notna(stored_vix) and src_vix is not None:
                vix_flag = "OK" if abs(float(stored_vix) - float(src_vix)) <= VIX_TOLERANCE else "MISMATCH"
            else:
                vix_flag = "no exact VIX session (as-of logic)"
            rec = {
                "source": source, "source_purchase_id": int(r["source_purchase_id"]),
                "ticker": r.get("ticker_normalized"), "traded_date": traded,
                "stored_vix": None if pd.isna(stored_vix) else round(float(stored_vix), 3),
                "source_vix": None if src_vix is None else round(float(src_vix), 3),
                "vix_check": vix_flag,
            }
            if source == "live":
                sid = r.get("security_id")
                sec = secs.loc[int(sid)] if pd.notna(sid) and int(sid) in secs.index else None
                rec["sec_ticker_primary"] = None if sec is None else sec["ticker_primary"]
                rec["ticker_check"] = (
                    "n/a" if sec is None
                    else ("OK" if str(rec["ticker"]).upper() in
                          {str(sec["ticker_primary"]).upper(), str(sec["ticker_reported"]).upper()} else "REVIEW")
                )
                rec["yahoo_sector"] = None if sec is None else sec["yahoo_sector"]
                pr = pdf.loc[int(r["source_purchase_id"])] if int(r["source_purchase_id"]) in pdf.index else None
                rec["parsed_ticker"] = None if pr is None else pr["parsed_ticker"]
                rec["parsed_raw_line"] = None if pr is None else str(pr["raw_line"])[:90]
            rows.append(rec)

    review = pd.DataFrame(rows)
    summary = []
    for check in ("vix_check", "ticker_check"):
        if check in review.columns:
            summary.append(review[check].value_counts().rename_axis(check).reset_index(name="n").to_dict("records"))
    return review, summary


def main() -> None:
    args = build_parser().parse_args()
    out = Path(args.output_dir)
    if out.exists():
        raise SystemExit(f"refusing to overwrite existing output: {out}")
    conn = sqlite3.connect(args.db_path)
    review, summary = run(conn, args)
    conn.close()

    out.mkdir(parents=True, exist_ok=False)
    review.to_csv(out / "source_spot_checks.csv", index=False)
    (out / "run_config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")
    note = ("<p><b>Automated flags:</b> vix_check / ticker_check. MISMATCH or REVIEW rows need a look. "
            "<b>Manual:</b> read parsed_raw_line vs ticker/asset (PDF parse) and confirm yahoo_sector against "
            "the vendor; market-price closes are already reproduced for all rows by the integrity audit.</p>")
    (out / "source_spot_checks.html").write_text(
        f"<!doctype html><meta charset='utf-8'><title>Source spot checks</title>"
        f"<style>body{{font-family:system-ui,Arial;margin:2rem}}table{{border-collapse:collapse;font-size:13px}}"
        f"td,th{{border:1px solid #ccc;padding:4px 7px}}</style><h1>Source spot checks (sample {len(review)})</h1>"
        f"{note}{review.to_html(index=False, border=0)}", encoding="utf-8")
    print(review.to_string(index=False))
    print("\nflag summary:", json.dumps(summary))
    print(f"\nWrote {out}/ (html + csv). Review any MISMATCH/REVIEW rows.")


if __name__ == "__main__":
    main()
