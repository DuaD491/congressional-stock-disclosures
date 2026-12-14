"""Compare realized top-decile tail capture across every fixed model.

Canonical inputs:

- historical: ``ml_baseline_events_spycandidate``
- live: ``ml_live_events_spyclean``
- VIX: ``market_vix_daily_cboe``
- active feature variant: ``exact_trade_size_sector_unknown``

For each complete test year Y from 2020 to 2025, every model is fitted through
Y minus 2 and scored once on Y. Year Y minus 1 is passed through the shared
matrix builder but does not select a model or affect the fixed ranking metrics.
The report adds realized top-decile tail capture to AUC, beat-SPY precision,
top-decile SPY excess, and yearly stability.

This is a retrospective descriptive comparison. It does not select a new
model, tune a feature, or evaluate a portfolio.
"""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from compare_all_models_nested_walkforward import active_model_names
from compare_all_models_threshold_portfolios import fit_all_model_scores
from compare_portfolio_threshold_methods import _prepare_three_way
from ml_core.data_canon import (
    CANONICAL_ACTIVE_FEATURE_VARIANT,
    CANONICAL_SAME_CLOSE_TABLES,
    CANONICAL_VIX_TABLE,
    run_stamp,
    write_run_stamp,
)
from ml_core.datasets import load_combined_events
from ml_core.metrics import evaluate, top_quantile_tail_metrics


TARGET_COL = "label_excess_20d"
RETURN_COL = "excess_return_20d"


def build_parser() -> argparse.ArgumentParser:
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
        "--active-feature-variant",
        default=CANONICAL_ACTIVE_FEATURE_VARIANT,
    )
    parser.add_argument("--start-test-year", type=int, default=2020)
    parser.add_argument("--end-test-year", type=int, default=2025)
    parser.add_argument("--top-tickers", type=int, default=100)
    parser.add_argument("--top-names", type=int, default=50)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser


def model_label(setup: str) -> str:
    labels = {
        "gaussian_nb_log1p": "GNB log1p",
        "gaussian_nb": "Plain GNB",
        "logistic_l2": "Logistic L2",
        "logistic_l1": "Logistic L1",
        "ridge_classifier": "Ridge classifier",
        "random_forest": "Random forest",
        "extra_trees": "Extra Trees",
        "gradient_boosting": "Gradient boosting",
        "hist_gradient_boosting": "Histogram gradient boosting",
        "shallow_mlp": "Shallow MLP",
        "xgboost": "XGBoost",
    }
    return labels.get(setup, setup)


def evaluate_year(
    events: pd.DataFrame,
    *,
    test_year: int,
    top_tickers: int,
    top_names: int,
) -> list[dict[str, object]]:
    """Fit every fixed setup through Y minus 2 and score year Y once."""
    years = events["year"]
    train, validation, test = _prepare_three_way(
        events,
        years <= test_year - 2,
        years == test_year - 1,
        years == test_year,
        top_tickers=top_tickers,
        top_names=top_names,
    )
    score_sets = fit_all_model_scores(train, validation, test)
    returns = test[RETURN_COL].to_numpy(dtype=float)
    rows: list[dict[str, object]] = []
    for setup in active_model_names():
        values = score_sets[setup]
        scores = values["test_scores"]
        ranking = evaluate(
            test,
            scores,
            target_col=TARGET_COL,
            return_col=RETURN_COL,
        )
        tail = top_quantile_tail_metrics(returns, scores, quantile=0.9)
        rows.append(
            {
                "test_year": int(test_year),
                "model": setup,
                "matrix": values["matrix"],
                "feature_count": int(values["feature_count"]),
                "model_train_through": int(test_year - 2),
                "validation_year": int(test_year - 1),
                "test_events": int(len(test)),
                "auc": ranking["auc"],
                "top_decile_beat_spy_precision": ranking[
                    "precision_top_decile"
                ],
                "top_decile_excess": ranking["mean_return_top_decile"],
                **tail,
            }
        )
    return rows


def summarize(yearly: pd.DataFrame) -> pd.DataFrame:
    """Create equal-year and pooled tail-capture summaries by model."""
    rows: list[dict[str, object]] = []
    for setup in active_model_names():
        model = yearly[yearly["model"].eq(setup)]
        if model.empty:
            continue
        rows.append(
            {
                "model": setup,
                "years": int(model["test_year"].nunique()),
                "mean_auc": float(model["auc"].mean()),
                "mean_top_decile_beat_spy_precision": float(
                    model["top_decile_beat_spy_precision"].mean()
                ),
                "mean_tail_capture": float(model["tail_recall"].mean()),
                "median_tail_capture": float(model["tail_recall"].median()),
                "pooled_tail_capture": float(
                    model["overlap_count"].sum()
                    / model["actual_tail_count"].sum()
                ),
                "mean_capture_lift": float(model["capture_lift"].mean()),
                "mean_top_decile_excess": float(
                    model["top_decile_excess"].mean()
                ),
                "median_top_decile_excess": float(
                    model["top_decile_excess"].median()
                ),
                "positive_top_decile_excess_years": int(
                    (model["top_decile_excess"] > 0).sum()
                ),
                "total_tail_events": int(model["actual_tail_count"].sum()),
                "total_tail_events_captured": int(
                    model["overlap_count"].sum()
                ),
            }
        )
    return pd.DataFrame(rows).sort_values(
        ["mean_top_decile_excess", "mean_tail_capture"],
        ascending=False,
    ).reset_index(drop=True)


def pct(value: object) -> str:
    return "" if pd.isna(value) else f"{float(value):.2%}"


def number(value: object, digits: int = 3) -> str:
    return "" if pd.isna(value) else f"{float(value):.{digits}f}"


def render_html(yearly: pd.DataFrame, summary: pd.DataFrame) -> str:
    """Render a plain-language interpretation page."""
    summary_rows = []
    for row in summary.itertuples(index=False):
        summary_rows.append(
            "<tr>"
            f"<td>{html.escape(model_label(row.model))}</td>"
            f"<td class='num'>{number(row.mean_auc, 4)}</td>"
            f"<td class='num'>{pct(row.mean_top_decile_beat_spy_precision)}</td>"
            f"<td class='num'>{pct(row.mean_tail_capture)}</td>"
            f"<td class='num'>{number(row.mean_capture_lift, 2)}x</td>"
            f"<td class='num'>{pct(row.mean_top_decile_excess)}</td>"
            f"<td class='num'>{row.positive_top_decile_excess_years}/{row.years}</td>"
            "</tr>"
        )
    yearly_rows = []
    for row in yearly.sort_values(["test_year", "model"]).itertuples(
        index=False
    ):
        yearly_rows.append(
            "<tr>"
            f"<td>{row.test_year}</td>"
            f"<td>{html.escape(model_label(row.model))}</td>"
            f"<td class='num'>{row.test_events}</td>"
            f"<td class='num'>{number(row.auc, 4)}</td>"
            f"<td class='num'>{pct(row.top_decile_beat_spy_precision)}</td>"
            f"<td class='num'>{row.overlap_count}/{row.actual_tail_count}</td>"
            f"<td class='num'>{pct(row.tail_recall)}</td>"
            f"<td class='num'>{number(row.capture_lift, 2)}x</td>"
            f"<td class='num'>{pct(row.top_decile_excess)}</td>"
            "</tr>"
        )
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>All-model realized top-decile tail capture</title>
<style>
body{{font:15px/1.5 Arial,sans-serif;background:#f3f5f7;color:#14253b;margin:0}}
main{{max-width:1500px;margin:auto;padding:30px}}section{{background:#fff;
border:1px solid #d7dfe7;padding:20px;margin:18px 0}}.note{{border-left:5px solid
#28618f;background:#eaf1f7;padding:14px 18px}}.warn{{border-left-color:#a56816;
background:#fff4df}}.table{{overflow-x:auto}}table{{width:100%;border-collapse:
collapse}}th,td{{padding:7px;border-bottom:1px solid #dce3ea;text-align:left}}
th{{background:#e8edf2}}.num{{text-align:right;white-space:nowrap}}
</style></head><body><main>
<h1>Which models find the largest realized winners?</h1>
<p>Every model trains through Y minus 2 and is scored once on Y for each
complete test year from 2020 to 2025. The rows, target, and temporal rule match
the fixed thesis comparison.</p>
<div class="note"><b>Tail capture in plain language:</b> within each year, we
compare the model's highest-scoring ten percent with the ten percent of events
that later have the highest SPY excess returns. Tail capture is the share of
that realized return tail found by the model. A random ten-percent selection
would capture about ten percent.</div>
<section><h2>Equal-year model comparison</h2><div class="table"><table>
<thead><tr><th>Model</th><th class="num">AUC</th><th class="num">Beat-SPY
precision</th><th class="num">Tail capture</th><th class="num">Capture lift</th>
<th class="num">Top-decile excess</th><th class="num">Positive years</th></tr>
</thead><tbody>{''.join(summary_rows)}</tbody></table></div></section>
<section><h2>Yearly detail</h2><div class="table"><table><thead><tr>
<th>Year</th><th>Model</th><th class="num">Events</th><th class="num">AUC</th>
<th class="num">Beat-SPY precision</th><th class="num">Tail hits</th>
<th class="num">Tail capture</th><th class="num">Capture lift</th>
<th class="num">Top-decile excess</th></tr></thead>
<tbody>{''.join(yearly_rows)}</tbody></table></div></section>
<div class="note warn"><b>Limits:</b> this is a descriptive comparison across
retrospective development years. Testing many models increases the chance of a
favorable result by chance. Tail capture does not measure portfolio return and
does not show that the same features will identify future extreme winners.</div>
</main></body></html>"""


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.start_test_year > args.end_test_year:
        raise SystemExit("start test year must not exceed end test year")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise SystemExit(
            f"refusing to overwrite nonempty result directory: {args.output_dir}"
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
    events = events[events["entry_date"].notna()].copy()
    events["entry_date"] = pd.to_datetime(
        events["entry_date"], errors="raise"
    )

    rows: list[dict[str, object]] = []
    for test_year in range(args.start_test_year, args.end_test_year + 1):
        print(f"[tail capture] test year {test_year}", flush=True)
        rows.extend(
            evaluate_year(
                events,
                test_year=test_year,
                top_tickers=args.top_tickers,
                top_names=args.top_names,
            )
        )
    yearly = pd.DataFrame(rows)
    summary = summarize(yearly)
    yearly.to_csv(args.output_dir / "tail_capture_yearly.csv", index=False)
    summary.to_csv(args.output_dir / "tail_capture_summary.csv", index=False)
    (args.output_dir / "tail_capture.html").write_text(
        render_html(yearly, summary), encoding="utf-8"
    )
    stamp = run_stamp(
        tables={
            "historical": args.historical_table,
            "live": args.live_table,
            "vix": args.vix_table,
        },
        db_path=args.db_path,
        extra={
            "protocol": "fixed all-model realized top-decile tail capture",
            "start_test_year": args.start_test_year,
            "end_test_year": args.end_test_year,
            "fit_rule": "train through Y-2; score Y once",
            "target": TARGET_COL,
            "return": RETURN_COL,
            "quantile": 0.90,
            "models": active_model_names(),
            "active_feature_variant": args.active_feature_variant,
            "warning": "retrospective descriptive model comparison",
        },
    )
    write_run_stamp(args.output_dir / "run_config.json", stamp)
    print(
        json.dumps(
            {
                "output_dir": str(args.output_dir),
                "years": sorted(yearly["test_year"].unique().tolist()),
                "models": active_model_names(),
                "rows": int(len(yearly)),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
