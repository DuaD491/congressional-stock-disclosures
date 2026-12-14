"""Report sample attrition from the frozen canonical thesis event tables.

Inputs are named explicitly and the database is opened read only. The report
counts source rows, available labels, date-boundary retention, missing reasons,
and the final model-frame size. It does not rebuild or modify any table.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from ml_core.data_canon import (
    CANONICAL_ACTIVE_FEATURE_VARIANT,
    CANONICAL_SAME_CLOSE_TABLES,
    CANONICAL_VIX_TABLE,
    VERIFIED_CLEAN_COMBINED_ROWS,
    run_stamp,
)
from ml_core.datasets import load_combined_events

HISTORICAL_END = "2023-12-31"
LIVE_START = "2024-01-01"


def _identifier(value: str) -> str:
    if not value.replace("_", "").isalnum():
        raise ValueError(f"invalid SQLite identifier: {value!r}")
    return value


def source_summary(
    conn: sqlite3.Connection,
    *,
    source: str,
    table: str,
    boundary_sql: str,
) -> dict[str, object]:
    table = _identifier(table)
    total, labeled, boundary = conn.execute(
        f"""
        SELECT COUNT(*),
               SUM(CASE WHEN label_excess_20d IS NOT NULL
                             AND excess_return_20d IS NOT NULL THEN 1 ELSE 0 END),
               SUM(CASE WHEN label_excess_20d IS NOT NULL
                             AND excess_return_20d IS NOT NULL
                             AND {boundary_sql} THEN 1 ELSE 0 END)
        FROM {table}
        """
    ).fetchone()
    return {
        "source": source,
        "table": table,
        "source_rows": int(total),
        "labeled_rows_all_dates": int(labeled or 0),
        "labeled_rows_in_model_boundary": int(boundary or 0),
        "unlabeled_rows": int(total - (labeled or 0)),
    }


def missing_reason_counts(
    conn: sqlite3.Connection, *, source: str, table: str
) -> pd.DataFrame:
    table = _identifier(table)
    frame = pd.read_sql_query(
        f"""
        SELECT CASE
                 WHEN missing_reason IS NULL OR TRIM(missing_reason) = ''
                   THEN 'unrecorded'
                 ELSE missing_reason
               END AS reason,
               COUNT(*) AS rows
        FROM {table}
        WHERE label_excess_20d IS NULL OR excess_return_20d IS NULL
        GROUP BY 1
        ORDER BY rows DESC, reason
        """,
        conn,
    )
    frame.insert(0, "source", source)
    return frame


def grouped_labeled_counts(
    conn: sqlite3.Connection,
    *,
    source: str,
    table: str,
    boundary_sql: str,
    group_expression: str,
    group_name: str,
) -> pd.DataFrame:
    table = _identifier(table)
    frame = pd.read_sql_query(
        f"""
        SELECT {group_expression} AS {group_name}, COUNT(*) AS labeled_rows
        FROM {table}
        WHERE label_excess_20d IS NOT NULL
          AND excess_return_20d IS NOT NULL
          AND {boundary_sql}
        GROUP BY 1
        ORDER BY 1
        """,
        conn,
    )
    frame.insert(0, "source", source)
    return frame


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db-path", default="data/ptr.db")
    parser.add_argument(
        "--historical-table", default=CANONICAL_SAME_CLOSE_TABLES["historical"]
    )
    parser.add_argument("--live-table", default=CANONICAL_SAME_CLOSE_TABLES["live"])
    parser.add_argument("--vix-table", default=CANONICAL_VIX_TABLE)
    parser.add_argument(
        "--active-feature-variant", default=CANONICAL_ACTIVE_FEATURE_VARIANT
    )
    parser.add_argument(
        "--output-dir", default="generated_results/canonical_sample_attrition"
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    out = Path(args.output_dir)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"refusing to overwrite non-empty output: {out}")

    uri = f"file:{Path(args.db_path).resolve()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    sources = [
        source_summary(
            conn,
            source="historical",
            table=args.historical_table,
            boundary_sql=f"filed_date <= '{HISTORICAL_END}'",
        ),
        source_summary(
            conn,
            source="live_pipeline",
            table=args.live_table,
            boundary_sql=f"filed_date >= '{LIVE_START}'",
        ),
    ]
    reasons = pd.concat(
        [
            missing_reason_counts(
                conn, source="historical", table=args.historical_table
            ),
            missing_reason_counts(
                conn, source="live_pipeline", table=args.live_table
            ),
        ],
        ignore_index=True,
    )
    yearly = pd.concat(
        [
            grouped_labeled_counts(
                conn,
                source="historical",
                table=args.historical_table,
                boundary_sql=f"filed_date <= '{HISTORICAL_END}'",
                group_expression="substr(filed_date, 1, 4)",
                group_name="year",
            ),
            grouped_labeled_counts(
                conn,
                source="live_pipeline",
                table=args.live_table,
                boundary_sql=f"filed_date >= '{LIVE_START}'",
                group_expression="substr(filed_date, 1, 4)",
                group_name="year",
            ),
        ],
        ignore_index=True,
    )
    chamber = pd.concat(
        [
            grouped_labeled_counts(
                conn,
                source="historical",
                table=args.historical_table,
                boundary_sql=f"filed_date <= '{HISTORICAL_END}'",
                group_expression="COALESCE(chamber, 'unknown')",
                group_name="chamber",
            ),
            grouped_labeled_counts(
                conn,
                source="live_pipeline",
                table=args.live_table,
                boundary_sql=f"filed_date >= '{LIVE_START}'",
                group_expression="COALESCE(chamber, 'unknown')",
                group_name="chamber",
            ),
        ],
        ignore_index=True,
    )
    conn.close()

    loader_args = SimpleNamespace(
        db_path=args.db_path,
        historical_table=args.historical_table,
        live_table=args.live_table,
        vix_table=args.vix_table,
        active_feature_variant=args.active_feature_variant,
        top_tickers=0,
        top_names=0,
    )
    model_rows = len(load_combined_events(loader_args))
    boundary_rows = sum(row["labeled_rows_in_model_boundary"] for row in sources)
    if model_rows != boundary_rows or model_rows != VERIFIED_CLEAN_COMBINED_ROWS:
        raise SystemExit(
            "attrition count mismatch: "
            f"model_frame={model_rows}, boundary_labels={boundary_rows}, "
            f"expected={VERIFIED_CLEAN_COMBINED_ROWS}"
        )

    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(sources).to_csv(out / "source_summary.csv", index=False)
    reasons.to_csv(out / "missing_reasons.csv", index=False)
    yearly.to_csv(out / "labeled_by_year.csv", index=False)
    chamber.to_csv(out / "labeled_by_chamber.csv", index=False)
    config = run_stamp(
        tables={
            "historical": args.historical_table,
            "live": args.live_table,
            "vix": args.vix_table,
        },
        db_path=args.db_path,
        extra={
            "active_feature_variant": args.active_feature_variant,
            "historical_end": HISTORICAL_END,
            "live_start": LIVE_START,
            "final_model_rows": model_rows,
        },
    )
    (out / "run_config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )
    print(pd.DataFrame(sources).to_string(index=False))
    print(f"\nVerified final model frame: {model_rows:,} rows")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
