"""Audit every event and active feature against current source data.

Default same-close inputs:

- historical events: ``ml_baseline_events_spycandidate``
- live events: ``ml_live_events_spyclean``
- historical prices: ``ml_baseline_prices_daily``
- live prices: ``prices_daily`` joined by the event's ``security_id``
- historical lineage: ``ml_baseline_purchases``
- live lineage: ``trades_normalized`` -> ``parsed_transactions``

The command is read-only. It writes a new audit directory and exits non-zero
when any ERROR is found unless ``--report-only`` is supplied. It never repairs,
refreshes, or replaces event tables.
"""
from __future__ import annotations

import argparse
import html
import json
import sqlite3
from pathlib import Path

import pandas as pd

from ml_core.datasets import (
    HISTORICAL_END,
    LIVE_START,
    build_cotrade_universe,
    load_combined_events,
)
from ml_core.data_canon import CANONICAL_SAME_CLOSE_TABLES
from ml_core.event_integrity import (
    audit_active_features,
    audit_co_trade_counts,
    audit_event_rows,
    audit_missing_reason_precedence,
    audit_point_in_time_features,
    audit_ticker_prior_exact,
    audit_unresolved_rows,
)


DEFAULT_HISTORICAL = CANONICAL_SAME_CLOSE_TABLES["historical"]
DEFAULT_LIVE = CANONICAL_SAME_CLOSE_TABLES["live"]
DEFAULT_OUTPUT = Path("generated_results/full_event_feature_integrity_audit")


def parser() -> argparse.ArgumentParser:
    out = argparse.ArgumentParser(description=__doc__)
    out.add_argument("--db-path", default="data/ptr.db")
    out.add_argument("--historical-table", default=DEFAULT_HISTORICAL)
    out.add_argument("--live-table", default=DEFAULT_LIVE)
    out.add_argument("--output-dir", default=str(DEFAULT_OUTPUT))
    out.add_argument("--entry-timing", choices=("same_close", "next_close"), default="same_close")
    out.add_argument("--holding-days", type=int, default=20)
    out.add_argument("--report-only", action="store_true", help="Write failures but exit zero.")
    return out


def _read(conn: sqlite3.Connection, query: str) -> pd.DataFrame:
    return pd.read_sql_query(query, conn)


def historical_prices(conn: sqlite3.Connection, event_table: str) -> pd.DataFrame:
    return _read(
        conn,
        f"""
        SELECT p.ticker_normalized, p.date, p.close
        FROM ml_baseline_prices_daily p
        JOIN (SELECT DISTINCT ticker_normalized FROM {event_table}) e
          ON e.ticker_normalized = p.ticker_normalized
        WHERE p.close IS NOT NULL
        UNION
        SELECT ticker_normalized, date, close
        FROM ml_baseline_prices_daily
        WHERE ticker_normalized = 'SPY' AND close IS NOT NULL
        """,
    )


def live_prices(conn: sqlite3.Connection, event_table: str) -> pd.DataFrame:
    return _read(
        conn,
        f"""
        SELECT e.ticker_normalized, p.date, p.close
        FROM (SELECT DISTINCT ticker_normalized, security_id FROM {event_table}
              WHERE security_id IS NOT NULL) e
        JOIN prices_daily p ON p.security_id = e.security_id
        WHERE p.close IS NOT NULL
        UNION
        SELECT 'SPY' AS ticker_normalized, p.date, p.close
        FROM prices_daily p
        WHERE p.security_id = (
            SELECT benchmark_security_id FROM {event_table}
            WHERE benchmark_security_id IS NOT NULL LIMIT 1
        ) AND p.close IS NOT NULL
        """,
    )


def lineage_issues(
    conn: sqlite3.Connection,
    historical: pd.DataFrame,
    live: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []

    hist_source = set(
        _read(conn, "SELECT id FROM ml_baseline_purchases")["id"].astype(int)
    )
    hist_events = set(pd.to_numeric(historical["source_purchase_id"], errors="coerce").dropna().astype(int))
    for source_id in sorted(hist_source - hist_events):
        rows.append({
            "source": "historical", "source_purchase_id": source_id, "ticker": None,
            "check": "missing_event_row", "severity": "error", "actual": "absent",
            "expected": "one event or unresolved row",
            "detail": "Historical source purchase disappeared instead of carrying an explicit missing_reason.",
        })
    for source_id in sorted(hist_events - hist_source):
        rows.append({
            "source": "historical", "source_purchase_id": source_id, "ticker": None,
            "check": "orphan_event_row", "severity": "error", "actual": "no source purchase",
            "expected": "existing ml_baseline_purchases row", "detail": "Event lineage is broken.",
        })

    live_source = _read(
        conn,
        """
        SELECT tn.id, tn.parsed_transaction_id,
               CASE WHEN pt.id IS NULL THEN 1 ELSE 0 END AS orphan
        FROM trades_normalized tn
        LEFT JOIN parsed_transactions pt ON pt.id = tn.parsed_transaction_id
        WHERE tn.exclude_reason IS NULL
        """,
    )
    live_events = set(pd.to_numeric(live["source_purchase_id"], errors="coerce").dropna().astype(int))
    valid_live = set(live_source.loc[live_source["orphan"].eq(0), "id"].astype(int))
    for row in live_source.loc[live_source["orphan"].eq(1)].itertuples(index=False):
        rows.append({
            "source": "live", "source_purchase_id": int(row.id), "ticker": None,
            "check": "orphan_normalized_trade", "severity": "error",
            "actual": f"missing parsed_transaction_id={row.parsed_transaction_id}",
            "expected": "existing parsed transaction", "detail": "Normalized trade has no parent filing transaction.",
        })
    for source_id in sorted(valid_live - live_events):
        rows.append({
            "source": "live", "source_purchase_id": source_id, "ticker": None,
            "check": "missing_event_row", "severity": "error", "actual": "absent",
            "expected": "one event or unresolved row",
            "detail": "Eligible live trade disappeared instead of carrying an explicit missing_reason.",
        })
    for source_id in sorted(live_events - valid_live):
        rows.append({
            "source": "live", "source_purchase_id": source_id, "ticker": None,
            "check": "orphan_event_row", "severity": "error", "actual": "no valid source trade",
            "expected": "eligible normalized trade with parent", "detail": "Event lineage is broken.",
        })
    return pd.DataFrame(rows)


def _summary(issues: pd.DataFrame) -> pd.DataFrame:
    if issues.empty:
        return pd.DataFrame(columns=["source", "severity", "check", "n"])
    return (
        issues.groupby(["source", "severity", "check"], dropna=False)
        .size().rename("n").reset_index().sort_values(["severity", "n"], ascending=[True, False])
    )


def _write_html(
    path: Path,
    *,
    config: dict[str, object],
    row_counts: pd.DataFrame,
    summary: pd.DataFrame,
) -> None:
    total_errors = int(summary.loc[summary["severity"].eq("error"), "n"].sum()) if not summary.empty else 0
    status = "FAIL" if total_errors else "PASS"
    table_style = "border-collapse:collapse;width:100%;font-size:14px"
    html_text = f"""<!doctype html><html><head><meta charset="utf-8"><title>Event and feature integrity audit</title>
<style>body{{font-family:Arial,sans-serif;max-width:1200px;margin:30px auto;color:#172033}}h1{{margin-bottom:4px}}
.fail{{color:#a11}}.pass{{color:#075}}table{{{table_style}}}th,td{{padding:8px;border-bottom:1px solid #d8dee8;text-align:left}}
.note{{background:#fff4d6;border-left:4px solid #d69b00;padding:12px;margin:18px 0}}</style></head><body>
<h1>Full Event And Feature Integrity Audit</h1><h2 class="{status.lower()}">{status}: {total_errors:,} errors</h2>
<div class="note"><b>Fail-closed meaning:</b> a labeled event is accepted only when stock and SPY use the exact same market-calendar entry and exit sessions and every return, label, momentum value, lineage link, and active-feature relationship reproduces. Missing stock bars are unresolved; the audit never substitutes a later price.</div>
<p><b>Inputs:</b> historical <code>{html.escape(str(config['historical_table']))}</code>; live <code>{html.escape(str(config['live_table']))}</code>; entry timing <code>{config['entry_timing']}</code>; holding period {config['holding_days']} sessions.</p>
<h2>Rows Audited</h2>{row_counts.to_html(index=False, border=0)}
<h2>Failures By Check</h2>{summary.to_html(index=False, border=0) if not summary.empty else '<p>No failures.</p>'}
<h2>Limits</h2><p>This verifies deterministic construction against the current local source tables. It cannot prove that vendor ticker mappings, Yahoo sector metadata, parsed PDF text, committee-source records, or external market data are historically correct; those require separate source-level audits. Existing failures mean the current tables must not be treated as a clean frozen sample.</p>
</body></html>"""
    path.write_text(html_text, encoding="utf-8")


def main() -> None:
    args = parser().parse_args()
    output = Path(args.output_dir)
    if output.exists():
        raise SystemExit(f"refusing to overwrite existing audit directory: {output}")

    conn = sqlite3.connect(args.db_path)
    historical = _read(conn, f"SELECT * FROM {args.historical_table}")
    live = _read(conn, f"SELECT * FROM {args.live_table}")
    hist_prices = historical_prices(conn, args.historical_table)
    current_prices = live_prices(conn, args.live_table)

    event_issues = pd.concat(
        [
            audit_event_rows(
                historical, hist_prices, source="historical",
                holding_days=args.holding_days, entry_timing=args.entry_timing,
            ),
            audit_event_rows(
                live, current_prices, source="live",
                holding_days=args.holding_days, entry_timing=args.entry_timing,
            ),
            audit_unresolved_rows(historical, source="historical"),
            audit_unresolved_rows(live, source="live"),
            audit_missing_reason_precedence(
                historical, hist_prices, source="historical",
                holding_days=args.holding_days, entry_timing=args.entry_timing,
            ),
            audit_missing_reason_precedence(
                live, current_prices, source="live",
                holding_days=args.holding_days, entry_timing=args.entry_timing,
            ),
            lineage_issues(conn, historical, live),
        ],
        ignore_index=True,
    )
    conn.close()

    # Enrichment is recomputed by the same production loader, then domain and
    # cross-column relationships are independently checked, and the point-in-time
    # history features are re-derived by a second naive implementation.
    combined = load_combined_events(args)
    combined["filed_month"] = pd.to_datetime(combined["filed_date"], errors="coerce").dt.month.astype("Int64").astype(str)

    # Exact point-in-time recomputes need the full event-table universes (all
    # rows, labeled or not) with the same source boundaries the loader uses:
    # historical filings on/before 2023, live filings from 2024.
    def _universe_slice(frame: pd.DataFrame, keep: str) -> pd.DataFrame:
        f = pd.to_datetime(frame["filed_date"], errors="coerce")
        mask = f <= HISTORICAL_END if keep == "historical" else f >= LIVE_START
        out = frame.loc[mask, ["ticker_normalized", "filed_date"]].copy()
        out = out[out["ticker_normalized"].astype(str).str.strip() != ""]
        return out
    ticker_universe = pd.concat(
        [_universe_slice(historical, "historical"), _universe_slice(live, "live")],
        ignore_index=True,
    )

    cotrade_universe = build_cotrade_universe(historical, live)
    feature_issues = pd.concat(
        [
            audit_active_features(combined),
            audit_point_in_time_features(combined),
            audit_ticker_prior_exact(combined, ticker_universe),
            audit_co_trade_counts(combined, cotrade_universe),
        ],
        ignore_index=True,
    )
    issues = pd.concat([event_issues, feature_issues], ignore_index=True)
    summary = _summary(issues)
    row_counts = pd.DataFrame(
        [
            {"dataset": "historical events", "rows": len(historical), "labeled": historical["label_excess_20d"].notna().sum()},
            {"dataset": "live events", "rows": len(live), "labeled": live["label_excess_20d"].notna().sum()},
            {"dataset": "combined active-feature frame", "rows": len(combined), "labeled": combined["label_excess_20d"].notna().sum()},
        ]
    )
    config = {
        "db_path": args.db_path,
        "historical_table": args.historical_table,
        "live_table": args.live_table,
        "entry_timing": args.entry_timing,
        "holding_days": args.holding_days,
    }
    output.mkdir(parents=True, exist_ok=False)
    issues.to_csv(output / "integrity_failures.csv", index=False)
    summary.to_csv(output / "integrity_summary.csv", index=False)
    row_counts.to_csv(output / "row_counts.csv", index=False)
    (output / "run_config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    _write_html(output / "event_feature_integrity.html", config=config, row_counts=row_counts, summary=summary)

    total_errors = int((issues["severity"] == "error").sum()) if not issues.empty else 0
    print(json.dumps({"output_dir": str(output), "errors": total_errors, "checks": summary.to_dict("records")}, indent=2))
    if total_errors and not args.report_only:
        raise SystemExit(f"integrity audit failed with {total_errors} errors; see {output}")


if __name__ == "__main__":
    main()
