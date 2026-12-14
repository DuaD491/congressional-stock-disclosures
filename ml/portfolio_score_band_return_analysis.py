"""Compare q90-q95 and q95-plus portfolio signal returns.

Canonical inputs:

- historical: ``ml_baseline_events_spycandidate``
- live: ``ml_live_events_spyclean``
- VIX: ``market_vix_daily_cboe``
- active feature variant: ``exact_trade_size_sector_unknown``

For outer year Y, a fixed Gaussian NB variant is fitted through Y-2. Score
thresholds are the 90th and 95th percentiles of Y-1 validation scores. Test
rows are assigned to q90-q95 or q95-plus without using test outcomes.

This reports signal-level 20-session stock, SPY, and SPY-excess returns. It is
not a realized portfolio comparison because cash constraints determine which
signals are filled. Complete years 2020-2025 are summarized; partial 2026 is
reported separately.
"""

from __future__ import annotations

import argparse
import html
import json
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from ml_core.data_canon import (
    CANONICAL_ACTIVE_FEATURE_VARIANT,
    CANONICAL_SAME_CLOSE_TABLES,
    CANONICAL_VIX_TABLE,
    run_stamp,
    write_run_stamp,
)
from ml_core.datasets import load_combined_events
from traded_score_spike_analysis import select_traded


RETURN_COLS = [
    "forward_return_20d",
    "benchmark_return_20d",
    "excess_return_20d",
]
BAND_ORDER = ["q90_95", "q95_plus"]


def summarize_bands(
    frame: pd.DataFrame,
    group_cols: list[str],
) -> pd.DataFrame:
    """Calculate transparent return statistics by score band."""
    required = {"band", *RETURN_COLS}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"selected rows missing columns: {missing}")
    rows: list[dict[str, object]] = []
    for keys, group in frame.groupby(
        [*group_cols, "band"], sort=True, observed=True
    ):
        values = keys if isinstance(keys, tuple) else (keys,)
        key_values = values[:-1]
        band = values[-1]
        row = dict(zip(group_cols, key_values, strict=True))
        excess = pd.to_numeric(group["excess_return_20d"], errors="raise")
        stock = pd.to_numeric(group["forward_return_20d"], errors="raise")
        spy = pd.to_numeric(group["benchmark_return_20d"], errors="raise")
        row.update(
            {
                "band": str(band),
                "n": int(len(group)),
                "mean_stock_return": float(stock.mean()),
                "mean_spy_return": float(spy.mean()),
                "mean_excess_return": float(excess.mean()),
                "median_excess_return": float(excess.median()),
                "beat_spy_rate": float((excess > 0).mean()),
                "positive_stock_rate": float((stock > 0).mean()),
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)


def band_differences(
    summaries: pd.DataFrame,
    group_cols: list[str],
) -> pd.DataFrame:
    """Return q95-plus minus q90-q95 differences for each group."""
    metrics = [
        "mean_stock_return",
        "mean_spy_return",
        "mean_excess_return",
        "median_excess_return",
        "beat_spy_rate",
        "positive_stock_rate",
    ]
    rows: list[dict[str, object]] = []
    grouped = summaries.groupby(group_cols, sort=True) if group_cols else [((), summaries)]
    for keys, group in grouped:
        indexed = group.set_index("band")
        if not set(BAND_ORDER).issubset(indexed.index):
            continue
        key_values = keys if isinstance(keys, tuple) else (keys,)
        if not group_cols:
            key_values = ()
        row = dict(zip(group_cols, key_values, strict=True))
        row["q90_95_n"] = int(indexed.loc["q90_95", "n"])
        row["q95_plus_n"] = int(indexed.loc["q95_plus", "n"])
        for metric in metrics:
            row[f"delta_{metric}"] = float(
                indexed.loc["q95_plus", metric]
                - indexed.loc["q90_95", metric]
            )
        rows.append(row)
    return pd.DataFrame(rows)


def _display(frame: pd.DataFrame) -> str:
    display = frame.copy()
    for col in display.columns:
        if any(
            token in col
            for token in ["return", "rate"]
        ):
            display[col] = display[col].map(
                lambda value: "" if pd.isna(value) else f"{value:.2%}"
            )
    return display.to_html(index=False, border=0, escape=True)


def render_html(
    overall: pd.DataFrame,
    overall_diff: pd.DataFrame,
    yearly: pd.DataFrame,
    yearly_diff: pd.DataFrame,
    monthly: pd.DataFrame,
    monthly_diff: pd.DataFrame,
    *,
    gnb_variant: str,
) -> str:
    delta = overall_diff.iloc[0]
    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>q90-q95 versus q95-plus return comparison</title>
<style>
body{{font-family:Arial,sans-serif;background:#f4f6f8;color:#10233f;margin:0}}
main{{max-width:1500px;margin:auto;padding:30px}} section{{background:#fff;
border:1px solid #d7e0e8;padding:20px;margin:18px 0}} p,li{{line-height:1.5}}
.note{{border-left:5px solid #13795b;background:#eaf6f1;padding:13px 17px}}
.warn{{border-left-color:#b66b00;background:#fff4df}} table{{width:100%;
border-collapse:collapse;font-size:13px}} th{{background:#e8edf3}} th,td{{
padding:8px;border-bottom:1px solid #d8e0e8;text-align:right}}
th:first-child,td:first-child{{text-align:left}} @media(max-width:900px){{
main{{padding:14px;overflow-x:auto}}}}
</style></head><body><main>
<h1>q90-q95 versus q95-plus signals</h1>
<p>Generated {generated}. Fixed GNB <code>{gnb_variant}</code> matrix, validation-derived thresholds,
complete test years 2020&ndash;2025; partial 2026 separate.</p>
<div class="note"><b>Threshold meaning:</b> q90 and q95 are percentiles of the
previous validation year's score distribution, not literal 90% and 95%
probabilities. The comparison is leakage-safe at the outer-year level because
test outcomes do not set either threshold.</div>
<section><h2>Main difference</h2>
<p>Relative to q90-q95 signals, q95-plus signals change mean 20-session stock
return by <b>{delta['delta_mean_stock_return']:+.2%}</b>, mean SPY return by
<b>{delta['delta_mean_spy_return']:+.2%}</b>, and mean SPY-excess by
<b>{delta['delta_mean_excess_return']:+.2%}</b>. Their beat-SPY rate changes by
<b>{delta['delta_beat_spy_rate']:+.2%}</b>.</p></section>
<section><h2>Complete-year bands</h2>{_display(overall)}</section>
<section><h2>q95-plus minus q90-q95</h2>{_display(overall_diff)}</section>
<section><h2>Yearly bands</h2>{_display(yearly)}</section>
<section><h2>Yearly differences</h2>{_display(yearly_diff)}</section>
<section><h2>Monthly bands, complete years</h2>{_display(monthly)}</section>
<section><h2>Monthly differences</h2>{_display(monthly_diff)}</section>
<div class="note warn"><b>Caveats:</b> these are returns of all qualifying
signals, not only filled orders. The result is retrospective development
evidence, outcomes overlap, and differences may be noisy. A proposed
month-specific threshold portfolio must still be simulated with unchanged
cash, sizing, timing, and cost rules.</div>
</main></body></html>"""


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db-path", default="data/ptr.db")
    parser.add_argument(
        "--historical-table",
        default=CANONICAL_SAME_CLOSE_TABLES["historical"],
    )
    parser.add_argument(
        "--live-table", default=CANONICAL_SAME_CLOSE_TABLES["live"]
    )
    parser.add_argument("--vix-table", default=CANONICAL_VIX_TABLE)
    parser.add_argument(
        "--active-feature-variant", default=CANONICAL_ACTIVE_FEATURE_VARIANT
    )
    parser.add_argument("--start-test-year", type=int, default=2020)
    parser.add_argument("--end-test-year", type=int, default=2025)
    parser.add_argument("--complete-through-year", type=int, default=2025)
    parser.add_argument("--top-tickers", type=int, default=100)
    parser.add_argument("--top-names", type=int, default=50)
    parser.add_argument(
        "--gnb-variant",
        choices=("baseline", "log1p"),
        default="baseline",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise SystemExit(
            f"refusing to overwrite non-empty result directory: {args.output_dir}"
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)

    events = load_combined_events(
        SimpleNamespace(
            db_path=args.db_path,
            historical_table=args.historical_table,
            live_table=args.live_table,
            vix_table=args.vix_table,
            active_feature_variant=args.active_feature_variant,
        )
    )
    selected = select_traded(
        events,
        start_test_year=args.start_test_year,
        end_test_year=args.end_test_year,
        top_tickers=args.top_tickers,
        top_names=args.top_names,
        variant=args.gnb_variant,
    )
    selected["filed_date"] = pd.to_datetime(
        selected["filed_date"], errors="raise"
    )
    selected["filed_month"] = selected["filed_date"].dt.month.astype(int)
    selected["month"] = selected["filed_date"].dt.strftime("%b")

    complete = selected[
        selected["test_year"] <= args.complete_through_year
    ].copy()
    partial = selected[
        selected["test_year"] > args.complete_through_year
    ].copy()
    overall = summarize_bands(complete, [])
    overall_diff = band_differences(overall, [])
    yearly = summarize_bands(selected, ["test_year"])
    yearly_diff = band_differences(yearly, ["test_year"])
    monthly = summarize_bands(complete, ["filed_month", "month"])
    monthly_diff = band_differences(monthly, ["filed_month", "month"])

    overall.to_csv(args.output_dir / "band_overall.csv", index=False)
    overall_diff.to_csv(args.output_dir / "band_overall_difference.csv", index=False)
    yearly.to_csv(args.output_dir / "band_by_year.csv", index=False)
    yearly_diff.to_csv(args.output_dir / "band_by_year_difference.csv", index=False)
    monthly.to_csv(args.output_dir / "band_by_month.csv", index=False)
    monthly_diff.to_csv(
        args.output_dir / "band_by_month_difference.csv", index=False
    )
    (args.output_dir / "score_band_return_comparison.html").write_text(
        render_html(
            overall,
            overall_diff,
            yearly,
            yearly_diff,
            monthly,
            monthly_diff,
            gnb_variant=args.gnb_variant,
        ),
        encoding="utf-8",
    )
    write_run_stamp(
        args.output_dir / "run_config.json",
        run_stamp(
            tables={
                "historical": args.historical_table,
                "live": args.live_table,
                "vix": args.vix_table,
            },
            db_path=args.db_path,
            extra={
                "active_feature_variant": args.active_feature_variant,
                "model": (
                    "gaussian_nb"
                    if args.gnb_variant == "baseline"
                    else f"gaussian_nb_{args.gnb_variant}"
                ),
                "gnb_variant": args.gnb_variant,
                "fit_rule": "train through Y-2; validation thresholds Y-1; test Y once",
                "start_test_year": args.start_test_year,
                "end_test_year": args.end_test_year,
                "complete_through_year": args.complete_through_year,
                "partial_rows": int(len(partial)),
            },
        ),
    )
    print(
        json.dumps(
            {
                "output_dir": str(args.output_dir),
                "complete_selected": int(len(complete)),
                "partial_selected": int(len(partial)),
                "overall": overall.to_dict("records"),
                "q95_minus_q90_95": overall_diff.to_dict("records"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
