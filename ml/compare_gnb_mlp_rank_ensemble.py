"""Compare 3/2/2 GaussianNB, focused 5/2/2 MLP, and their rank ensemble.

For every chronological split, both component models are trained on identical
rows but use their own documented design matrices. The ensemble converts each
component's ranking score to an empirical percentile using only that
component's training-score distribution, then averages the two percentiles
50/50.

The experiment reports:

1. fixed yearly walk-forward metrics and fixed-capital portfolios;
2. rolling inner-validation selection among the two components and ensemble;
3. one refit-and-test evaluation of the selected setup per outer year.

The focused MLP scaling and GNB duplication counts were developed
retrospectively, so this is development evidence rather than an untouched
prospective holdout.
"""
import argparse
import html
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.naive_bayes import GaussianNB

from compare_gnb_feature_variants import (
    _gnb_log_odds,
    _reference_percentiles,
    _two_way_split,
)
from ml_core.datasets import load_combined_events, split_year_with_buckets
from ml_core.design import build_focused_mlp_design_matrices
from ml_core.feature_config import (
    FOCUSED_MLP_FEATURE_SCALES,
    focused_mlp_numeric_cols,
)
from ml_core.gnb_features import build_gnb_design_matrices
from ml_core.metrics import evaluate
from ml_core.models import score_model, shallow_mlp_model
from ml_core.portfolio import simulate_fixed_capital
from nested_walkforward_selection import (
    MIN_INNER_FOLDS,
    MIN_INNER_TRAIN_YEARS,
    aggregate_folds,
    feasible_inner_validation_years,
    select_index,
)


TARGET_COL = "label_excess_20d"
RETURN_COL = "excess_return_20d"
GNB_SETUP = "gnb_log1p_dup_3_2_2"
MLP_SETUP = "mlp_focused_5x_2x_2x"
ENSEMBLE_SETUP = "rank_ensemble_gnb_322_mlp_522"
SETUPS = (GNB_SETUP, MLP_SETUP, ENSEMBLE_SETUP)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compare 3/2/2 GNB, focused 5/2/2 MLP, and rank ensemble."
    )
    parser.add_argument("--db-path", default="data/ptr.db")
    parser.add_argument("--historical-table", default="ml_baseline_events_spycandidate")
    parser.add_argument("--live-table", default="ml_live_events_spyclean")
    parser.add_argument("--start-test-year", type=int, default=2020)
    parser.add_argument("--end-test-year", type=int, default=2025)
    parser.add_argument("--min-inner-folds", type=int, default=MIN_INNER_FOLDS)
    parser.add_argument("--min-inner-train-years", type=int, default=MIN_INNER_TRAIN_YEARS)
    parser.add_argument("--capital", type=float, default=12000.0)
    parser.add_argument("--p90-notional", type=float, default=250.0)
    parser.add_argument("--p95-notional", type=float, default=500.0)
    parser.add_argument("--top-tickers", type=int, default=100)
    parser.add_argument("--top-names", type=int, default=50)
    parser.add_argument(
        "--output-dir",
        default=(
            "generated_results/"
            "gnb_mlp_rank_ensemble_322_522"
        ),
    )
    return parser


def _fit_components(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
) -> dict[str, dict[str, object]]:
    """Fit both components once and retain public and stable ranking scores."""
    train_y = train[TARGET_COL].to_numpy(dtype=int)

    gnb_train_x, gnb_val_x, gnb_test_x, gnb_names = build_gnb_design_matrices(
        train,
        validation,
        test,
        variant="log1p_dup_3_2_2",
    )
    gnb = GaussianNB()
    gnb.fit(gnb_train_x, train_y)

    mlp_train_x, mlp_val_x, mlp_test_x, mlp_names = (
        build_focused_mlp_design_matrices(
            train,
            validation,
            test,
            numeric_cols=focused_mlp_numeric_cols(),
            feature_scales=FOCUSED_MLP_FEATURE_SCALES,
        )
    )
    mlp = shallow_mlp_model()
    mlp.fit(mlp_train_x, train_y)
    mlp_train_scores = score_model(mlp, mlp_train_x)
    mlp_val_scores = score_model(mlp, mlp_val_x)
    mlp_test_scores = score_model(mlp, mlp_test_x)

    return {
        GNB_SETUP: {
            "train_rank_scores": _gnb_log_odds(gnb, gnb_train_x),
            "validation_rank_scores": _gnb_log_odds(gnb, gnb_val_x),
            "test_rank_scores": _gnb_log_odds(gnb, gnb_test_x),
            "validation_scores": score_model(gnb, gnb_val_x),
            "test_scores": score_model(gnb, gnb_test_x),
            "feature_count": len(gnb_names),
        },
        MLP_SETUP: {
            "train_rank_scores": mlp_train_scores,
            "validation_rank_scores": mlp_val_scores,
            "test_rank_scores": mlp_test_scores,
            "validation_scores": mlp_val_scores,
            "test_scores": mlp_test_scores,
            "feature_count": len(mlp_names),
        },
    }


def _setup_scores(
    components: dict[str, dict[str, object]],
    setup: str,
) -> tuple[np.ndarray, np.ndarray, object]:
    if setup in (GNB_SETUP, MLP_SETUP):
        component = components[setup]
        return (
            np.asarray(component["validation_scores"], dtype=float),
            np.asarray(component["test_scores"], dtype=float),
            int(component["feature_count"]),
        )
    if setup != ENSEMBLE_SETUP:
        raise ValueError(f"unknown setup: {setup!r}")

    val_ranks = []
    test_ranks = []
    counts = {}
    for component_name in (GNB_SETUP, MLP_SETUP):
        component = components[component_name]
        reference = np.asarray(component["train_rank_scores"], dtype=float)
        val_ranks.append(
            _reference_percentiles(
                reference,
                np.asarray(component["validation_rank_scores"], dtype=float),
            )
        )
        test_ranks.append(
            _reference_percentiles(
                reference,
                np.asarray(component["test_rank_scores"], dtype=float),
            )
        )
        counts[component_name] = int(component["feature_count"])
    return (
        np.mean(np.vstack(val_ranks), axis=0),
        np.mean(np.vstack(test_ranks), axis=0),
        json.dumps(counts, sort_keys=True),
    )


def _evaluate_setup(
    frame: pd.DataFrame,
    scores: np.ndarray,
) -> dict[str, object]:
    return evaluate(
        frame,
        scores,
        target_col=TARGET_COL,
        return_col=RETURN_COL,
    )


def run_fixed(
    events: pd.DataFrame,
    args: argparse.Namespace,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for test_year in range(args.start_test_year, args.end_test_year + 1):
        split = split_year_with_buckets(
            events,
            test_year,
            top_tickers=args.top_tickers,
            top_names=args.top_names,
        )
        if split is None:
            continue
        train, validation, test = split
        components = _fit_components(train, validation, test)
        for setup in SETUPS:
            val_scores, test_scores, feature_count = _setup_scores(components, setup)
            val_metrics = _evaluate_setup(validation, val_scores)
            test_metrics = _evaluate_setup(test, test_scores)
            portfolio = simulate_fixed_capital(
                db_path=args.db_path,
                test=test,
                test_scores=test_scores,
                q90=float(pd.Series(val_scores).quantile(0.90)),
                q95=float(pd.Series(val_scores).quantile(0.95)),
                capital=args.capital,
                p90_notional=args.p90_notional,
                p95_notional=args.p95_notional,
            )
            rows.append(
                {
                    "test_year": int(test_year),
                    "setup": setup,
                    "feature_count": feature_count,
                    "train_rows": int(len(train)),
                    "validation_rows": int(len(validation)),
                    "test_rows": int(len(test)),
                    "validation_auc": val_metrics["auc"],
                    "validation_top_decile_precision": val_metrics["precision_top_decile"],
                    "validation_top_decile_excess": val_metrics["mean_return_top_decile"],
                    "test_auc": test_metrics["auc"],
                    "test_top_decile_precision": test_metrics["precision_top_decile"],
                    "test_top_decile_excess": test_metrics["mean_return_top_decile"],
                    **portfolio,
                }
            )
    if not rows:
        raise SystemExit("No fixed GNB/MLP ensemble rows were produced.")
    return pd.DataFrame(rows)


def run_nested(
    events: pd.DataFrame,
    fixed: pd.DataFrame,
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    years = events["year"]
    candidate_rows: list[dict[str, object]] = []
    fold_rows: list[dict[str, object]] = []
    selected_rows: list[dict[str, object]] = []

    for outer_year in range(args.start_test_year, args.end_test_year + 1):
        inner_years = feasible_inner_validation_years(
            years.unique(),
            outer_year,
            min_train_years=args.min_inner_train_years,
        )
        if len(inner_years) < args.min_inner_folds:
            continue
        per_setup = {setup: [] for setup in SETUPS}

        for validation_year in inner_years:
            split = _two_way_split(
                events,
                years <= validation_year - 1,
                years == validation_year,
                top_tickers=args.top_tickers,
                top_names=args.top_names,
            )
            if split is None:
                continue
            inner_train, inner_validation = split
            components = _fit_components(
                inner_train,
                inner_validation,
                inner_validation,
            )
            for setup in SETUPS:
                val_scores, _duplicate, feature_count = _setup_scores(
                    components, setup
                )
                metrics = _evaluate_setup(inner_validation, val_scores)
                per_setup[setup].append(metrics)
                fold_rows.append(
                    {
                        "outer_test_year": int(outer_year),
                        "inner_validation_year": int(validation_year),
                        "setup": setup,
                        "feature_count": feature_count,
                        "val_auc": metrics["auc"],
                        "val_top_decile_precision": metrics["precision_top_decile"],
                        "val_top_decile_excess": metrics["mean_return_top_decile"],
                    }
                )

        candidates = []
        for setup in SETUPS:
            candidates.append(
                {
                    "outer_test_year": int(outer_year),
                    "setup": setup,
                    "inner_validation_years": ",".join(map(str, inner_years)),
                    **aggregate_folds(per_setup[setup]),
                    "selected": False,
                    "test_auc": np.nan,
                    "test_top_decile_precision": np.nan,
                    "test_top_decile_excess": np.nan,
                }
            )
        chosen = candidates[select_index(candidates)]
        chosen["selected"] = True

        outer_split = _two_way_split(
            events,
            years < outer_year,
            years == outer_year,
            top_tickers=args.top_tickers,
            top_names=args.top_names,
        )
        if outer_split is None:
            raise RuntimeError(f"outer split unexpectedly empty for {outer_year}")
        refit, outer_test = outer_split
        components = _fit_components(refit, outer_test, outer_test)
        test_scores, _duplicate, feature_count = _setup_scores(
            components, str(chosen["setup"])
        )
        test_metrics = _evaluate_setup(outer_test, test_scores)
        chosen["feature_count"] = feature_count
        chosen["test_auc"] = test_metrics["auc"]
        chosen["test_top_decile_precision"] = test_metrics["precision_top_decile"]
        chosen["test_top_decile_excess"] = test_metrics["mean_return_top_decile"]

        fixed_row = fixed[
            fixed["test_year"].eq(outer_year)
            & fixed["setup"].eq(chosen["setup"])
        ]
        if len(fixed_row) != 1:
            raise ValueError(f"missing fixed row for {outer_year}/{chosen['setup']}")
        fixed_values = fixed_row.iloc[0]
        selected_rows.append(
            {
                **chosen,
                "portfolio_total_return": fixed_values["portfolio_total_return"],
                "spy_monthly_dca_return": fixed_values["spy_monthly_dca_return"],
                "portfolio_excess_vs_monthly_spy": fixed_values[
                    "portfolio_excess_vs_monthly_spy"
                ],
                "orders_filled": fixed_values["orders_filled"],
            }
        )
        candidate_rows.extend(candidates)

    if not selected_rows:
        raise SystemExit("No nested GNB/MLP ensemble rows were produced.")
    return (
        pd.DataFrame(candidate_rows),
        pd.DataFrame(fold_rows),
        pd.DataFrame(selected_rows),
    )


def summarize_fixed(fixed: pd.DataFrame) -> pd.DataFrame:
    return (
        fixed.groupby("setup", as_index=False)
        .agg(
            years=("test_year", "nunique"),
            mean_auc=("test_auc", "mean"),
            mean_top_decile_precision=("test_top_decile_precision", "mean"),
            mean_top_decile_excess=("test_top_decile_excess", "mean"),
            positive_top_decile_years=(
                "test_top_decile_excess",
                lambda values: int((values > 0).sum()),
            ),
            median_top_decile_excess=("test_top_decile_excess", "median"),
            mean_portfolio_return=("portfolio_total_return", "mean"),
            mean_portfolio_excess=("portfolio_excess_vs_monthly_spy", "mean"),
            positive_portfolio_years=(
                "portfolio_excess_vs_monthly_spy",
                lambda values: int((values > 0).sum()),
            ),
            average_filled_orders=("orders_filled", "mean"),
        )
        .sort_values("setup")
    )


def _num(value: object) -> str:
    return "" if pd.isna(value) else f"{float(value):.4f}"


def _pct(value: object) -> str:
    return "" if pd.isna(value) else f"{float(value) * 100:.2f}%"


def write_html(
    fixed: pd.DataFrame,
    summary: pd.DataFrame,
    selected: pd.DataFrame,
    path: Path,
) -> None:
    summary_rows = "".join(
        "<tr>"
        f"<td><b>{html.escape(row.setup)}</b></td>"
        f"<td class='num'>{_num(row.mean_auc)}</td>"
        f"<td class='num'>{_num(row.mean_top_decile_precision)}</td>"
        f"<td class='num'>{_pct(row.mean_top_decile_excess)}</td>"
        f"<td class='num'>{_pct(row.median_top_decile_excess)}</td>"
        f"<td class='num'>{int(row.positive_top_decile_years)}/{int(row.years)}</td>"
        f"<td class='num'>{_pct(row.mean_portfolio_return)}</td>"
        f"<td class='num'>{_pct(row.mean_portfolio_excess)}</td>"
        f"<td class='num'>{int(row.positive_portfolio_years)}/{int(row.years)}</td>"
        "</tr>"
        for row in summary.itertuples(index=False)
    )
    yearly_rows = "".join(
        "<tr>"
        f"<td class='num'>{int(row.test_year)}</td>"
        f"<td>{html.escape(row.setup)}</td>"
        f"<td class='num'>{_num(row.test_auc)}</td>"
        f"<td class='num'>{_num(row.test_top_decile_precision)}</td>"
        f"<td class='num'>{_pct(row.test_top_decile_excess)}</td>"
        f"<td class='num'>{int(row.selected_signals)}</td>"
        f"<td class='num'>{int(row.orders_filled)}</td>"
        f"<td class='num'>{_pct(row.portfolio_total_return)}</td>"
        f"<td class='num'>{_pct(row.portfolio_excess_vs_monthly_spy)}</td>"
        "</tr>"
        for row in fixed.sort_values(["test_year", "setup"]).itertuples(index=False)
    )
    nested_rows = "".join(
        "<tr>"
        f"<td class='num'>{int(row.outer_test_year)}</td>"
        f"<td><b>{html.escape(row.setup)}</b></td>"
        f"<td>{html.escape(str(row.inner_validation_years))}</td>"
        f"<td class='num'>{_pct(row.mean_val_top_decile_excess)}</td>"
        f"<td class='num'>{_num(row.test_auc)}</td>"
        f"<td class='num'>{_num(row.test_top_decile_precision)}</td>"
        f"<td class='num'>{_pct(row.test_top_decile_excess)}</td>"
        f"<td class='num'>{_pct(row.portfolio_excess_vs_monthly_spy)}</td>"
        "</tr>"
        for row in selected.sort_values("outer_test_year").itertuples(index=False)
    )
    document = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>GNB 3/2/2 + MLP 5/2/2 Rank Ensemble</title>
<style>
:root{{--bg:#f5f6f8;--paper:#fff;--ink:#17212b;--muted:#617080;--line:#d8dee6;--head:#e9edf2;--green:#176b55;--warn:#8a6516}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--ink);font-family:Aptos,"Segoe UI",Arial,sans-serif;line-height:1.45}}
main{{max-width:1380px;margin:0 auto;padding:34px 24px 56px}}h1{{margin:0 0 8px;font-size:29px}}h2{{font-size:18px;margin:28px 0 9px}}
p{{color:var(--muted);max-width:1080px}}.note{{background:var(--paper);border:1px solid var(--line);border-left:4px solid var(--green);border-radius:8px;padding:12px 14px;margin:14px 0;color:var(--muted)}}
.warn{{border-left-color:var(--warn)}}.table-wrap{{overflow-x:auto;background:var(--paper);border:1px solid var(--line);border-radius:8px}}
table{{width:100%;border-collapse:collapse;font-size:13px}}th,td{{padding:8px 9px;border-bottom:1px solid #edf0f3;text-align:left;white-space:nowrap}}
th{{background:var(--head)}}.num{{text-align:right;font-variant-numeric:tabular-nums}}
</style></head><body><main>
<h1>GNB 3/2/2 + Focused MLP 5/2/2</h1>
<p>Fixed 50/50 training-reference percentile-rank ensemble, compared directly
with both component models over the requested test years.</p>
<div class="note"><b>Ensemble:</b> stable GNB log-odds and focused-MLP
probabilities are separately converted to percentiles using only their training
distributions. The two percentiles are averaged equally.</div>
<div class="note warn"><b>Retrospective:</b> both 3/2/2 GNB duplication and
5/2/2 MLP scaling were motivated using these development years. This is not an
untouched prospective holdout.</div>
<h2>Fixed Walk-Forward Summary</h2>
<div class="table-wrap"><table><thead><tr><th>Setup</th><th class="num">Mean AUC</th>
<th class="num">Top-decile precision</th><th class="num">Mean top-decile excess</th>
<th class="num">Median excess</th><th class="num">Positive years</th>
<th class="num">Portfolio</th><th class="num">Portfolio excess</th>
<th class="num">Positive portfolio</th></tr></thead><tbody>{summary_rows}</tbody></table></div>
<h2>Yearly Detail</h2>
<div class="table-wrap"><table><thead><tr><th class="num">Year</th><th>Setup</th>
<th class="num">AUC</th><th class="num">Top-decile precision</th>
<th class="num">Top-decile excess</th><th class="num">Signals</th>
<th class="num">Filled</th><th class="num">Portfolio</th>
<th class="num">Portfolio excess</th></tr></thead><tbody>{yearly_rows}</tbody></table></div>
<h2>Restricted Nested Selection</h2>
<div class="note">For each outer year, selection uses only aggregated rolling
validation folds before that year. The selected setup is then refit on all
earlier rows and evaluated once on the outer year.</div>
<div class="table-wrap"><table><thead><tr><th class="num">Outer year</th>
<th>Selected setup</th><th>Inner years</th><th class="num">Inner excess</th>
<th class="num">Test AUC</th><th class="num">Test precision</th>
<th class="num">Test excess</th><th class="num">Portfolio excess</th>
</tr></thead><tbody>{nested_rows}</tbody></table></div>
</main></body></html>"""
    path.write_text(document, encoding="utf-8")


def main() -> None:
    args = build_parser().parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    events = load_combined_events(args)
    for column in ("filed_date", "entry_date", "exit_date"):
        events[column] = pd.to_datetime(events[column])

    fixed = run_fixed(events, args)
    candidates, folds, selected = run_nested(events, fixed, args)
    summary = summarize_fixed(fixed)

    outputs = {
        "fixed_csv": output_dir / "ml_gnb_mlp_rank_ensemble_fixed.csv",
        "summary_csv": output_dir / "ml_gnb_mlp_rank_ensemble_summary.csv",
        "nested_candidates_csv": output_dir / "ml_gnb_mlp_rank_ensemble_nested_candidates.csv",
        "nested_folds_csv": output_dir / "ml_gnb_mlp_rank_ensemble_nested_folds.csv",
        "nested_selected_csv": output_dir / "ml_gnb_mlp_rank_ensemble_nested_selected.csv",
        "html": output_dir / "ml_gnb_mlp_rank_ensemble.html",
    }
    fixed.to_csv(outputs["fixed_csv"], index=False)
    summary.to_csv(outputs["summary_csv"], index=False)
    candidates.to_csv(outputs["nested_candidates_csv"], index=False)
    folds.to_csv(outputs["nested_folds_csv"], index=False)
    selected.to_csv(outputs["nested_selected_csv"], index=False)
    write_html(fixed, summary, selected, outputs["html"])
    print(
        json.dumps(
            {key: str(value) for key, value in outputs.items()}
            | {
                "setups": list(SETUPS),
                "selected_by_year": {
                    str(int(row.outer_test_year)): row.setup
                    for row in selected.itertuples(index=False)
                },
                "evaluation": "retrospective chronological comparison",
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
