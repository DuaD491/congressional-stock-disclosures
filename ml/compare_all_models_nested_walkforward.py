"""Compare every fixed model in nested expanding-window tests, 2020-2026.

Canonical inputs:

- historical: ``ml_baseline_events_spycandidate``
- live: ``ml_live_events_spyclean``
- VIX: ``market_vix_daily_cboe``
- active feature variant: ``exact_trade_size_sector_unknown``

Protocol for each outer test year Y:

1. Inner diagnostics use every feasible earlier validation year V < Y. Each
   inner model is trained on all years before V and evaluated on V.
2. Every fixed model is then refit on all labeled rows through Y-1.
3. Every model is evaluated exactly once on Y. No outer-year model selection
   is performed, so the report shows each model independently.

This is a retrospective nested walk-forward comparison, not an untouched
holdout. The 2026 window is partial. The script writes only to a new output
directory and refuses to overwrite an existing result.
"""
from __future__ import annotations

import argparse
import html
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone

from ml_core.data_canon import (
    CANONICAL_ACTIVE_FEATURE_VARIANT,
    CANONICAL_SAME_CLOSE_TABLES,
    CANONICAL_VIX_TABLE,
    run_stamp,
    write_run_stamp,
)
from ml_core.design import build_design_matrices
from ml_core.event_frame import add_derived_match_flags, apply_training_buckets
from ml_core.gnb_features import build_gnb_design_matrices
from ml_core.metrics import evaluate
from ml_core.models import model_specs, score_model
from ml_core.datasets import load_combined_events
from nested_walkforward_selection import feasible_inner_validation_years


TARGET_COL = "label_excess_20d"
RETURN_COL = "excess_return_20d"
LOG1P_SETUP = "gaussian_nb_log1p"
MODEL_ORDER = [
    LOG1P_SETUP,
    "gaussian_nb",
    "logistic_l2",
    "logistic_l1",
    "ridge_classifier",
    "random_forest",
    "extra_trees",
    "gradient_boosting",
    "hist_gradient_boosting",
    "shallow_mlp",
    "xgboost",
]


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
    parser.add_argument("--vix-table", default=CANONICAL_VIX_TABLE)
    parser.add_argument(
        "--active-feature-variant",
        default=CANONICAL_ACTIVE_FEATURE_VARIANT,
    )
    parser.add_argument("--start-test-year", type=int, default=2020)
    parser.add_argument("--end-test-year", type=int, default=2025)
    parser.add_argument("--min-inner-train-years", type=int, default=3)
    parser.add_argument("--min-inner-folds", type=int, default=2)
    parser.add_argument("--top-tickers", type=int, default=100)
    parser.add_argument("--top-names", type=int, default=50)
    parser.add_argument(
        "--output-dir",
        default=(
            "generated_results/"
            "all_models_nested_walkforward_2020_2026_20260726"
        ),
    )
    return parser


def active_model_names() -> list[str]:
    available = {name for name, _model in model_specs()}
    return [
        name
        for name in MODEL_ORDER
        if name == LOG1P_SETUP or name in available
    ]


def prepare_pair(
    events: pd.DataFrame,
    *,
    fit_mask: pd.Series,
    eval_mask: pd.Series,
    top_tickers: int,
    top_names: int,
) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    fit = events.loc[fit_mask].copy()
    evaluation = events.loc[eval_mask].copy()
    if fit.empty or evaluation.empty:
        return None
    fit, evaluation, _duplicate = apply_training_buckets(
        fit,
        evaluation,
        evaluation,
        top_tickers=top_tickers,
        top_names=top_names,
    )
    return add_derived_match_flags(fit), add_derived_match_flags(evaluation)


def evaluate_models(
    fit: pd.DataFrame,
    evaluation: pd.DataFrame,
) -> list[dict[str, object]]:
    """Fit every fixed model on one split and return evaluation metrics."""
    generic_fit, generic_eval, _duplicate, generic_names = build_design_matrices(
        fit,
        evaluation,
        evaluation,
        feature_mode="separate_momentum",
    )
    generic_fit = generic_fit[:, 1:]
    generic_eval = generic_eval[:, 1:]
    generic_feature_count = len(generic_names) - 1

    log_fit, log_eval, _duplicate, log_names = build_gnb_design_matrices(
        fit,
        evaluation,
        evaluation,
        variant="log1p",
    )
    base_models = dict(model_specs())
    rows: list[dict[str, object]] = []
    for setup in active_model_names():
        if setup == LOG1P_SETUP:
            model = clone(base_models["gaussian_nb"])
            fit_x, eval_x = log_fit, log_eval
            feature_count = len(log_names)
            matrix = "gnb_log1p"
        else:
            model = clone(base_models[setup])
            fit_x, eval_x = generic_fit, generic_eval
            feature_count = generic_feature_count
            matrix = "generic_separate_momentum"
        model.fit(fit_x, fit[TARGET_COL].to_numpy(dtype=int))
        scores = score_model(model, eval_x)
        metrics = evaluate(
            evaluation,
            scores,
            target_col=TARGET_COL,
            return_col=RETURN_COL,
        )
        rows.append(
            {
                "setup": setup,
                "matrix": matrix,
                "feature_count": int(feature_count),
                "fit_rows": int(len(fit)),
                "evaluation_rows": int(len(evaluation)),
                "auc": metrics["auc"],
                "top_decile_precision": metrics["precision_top_decile"],
                "top_decile_excess": metrics["mean_return_top_decile"],
                "mean_excess_all": metrics["mean_return_all"],
            }
        )
    return rows


def build_inner_folds(
    events: pd.DataFrame,
    *,
    end_test_year: int,
    min_inner_train_years: int,
    top_tickers: int,
    top_names: int,
) -> pd.DataFrame:
    years = events["year"]
    validation_years = feasible_inner_validation_years(
        years.unique(),
        end_test_year + 1,
        min_train_years=min_inner_train_years,
    )
    rows: list[dict[str, object]] = []
    for validation_year in validation_years:
        print(
            f"[inner] validation {validation_year}: "
            f"train through {validation_year - 1}",
            flush=True,
        )
        split = prepare_pair(
            events,
            fit_mask=years < validation_year,
            eval_mask=years == validation_year,
            top_tickers=top_tickers,
            top_names=top_names,
        )
        if split is None:
            continue
        fit, validation = split
        for row in evaluate_models(fit, validation):
            rows.append(
                {
                    "inner_validation_year": int(validation_year),
                    "inner_train_year_min": int(fit["year"].min()),
                    "inner_train_year_max": int(fit["year"].max()),
                    "inner_train_year_count": int(fit["year"].nunique()),
                    **row,
                }
            )
    return pd.DataFrame(rows)


def run_outer_years(
    events: pd.DataFrame,
    inner: pd.DataFrame,
    *,
    start_test_year: int,
    end_test_year: int,
    min_inner_folds: int,
    top_tickers: int,
    top_names: int,
) -> tuple[pd.DataFrame, list[dict[str, object]]]:
    years = events["year"]
    rows: list[dict[str, object]] = []
    skipped: list[dict[str, object]] = []
    for test_year in range(start_test_year, end_test_year + 1):
        print(
            f"[outer] test {test_year}: train through {test_year - 1}",
            flush=True,
        )
        prior_inner = inner.loc[inner["inner_validation_year"] < test_year]
        inner_year_count = int(prior_inner["inner_validation_year"].nunique())
        if inner_year_count < min_inner_folds:
            skipped.append(
                {
                    "test_year": test_year,
                    "reason": (
                        f"only {inner_year_count} feasible inner folds; "
                        f"requires {min_inner_folds}"
                    ),
                }
            )
            continue
        split = prepare_pair(
            events,
            fit_mask=years < test_year,
            eval_mask=years == test_year,
            top_tickers=top_tickers,
            top_names=top_names,
        )
        if split is None:
            skipped.append(
                {"test_year": test_year, "reason": "empty fit or test split"}
            )
            continue
        fit, test = split
        outer_metrics = evaluate_models(fit, test)
        for row in outer_metrics:
            setup_inner = prior_inner.loc[prior_inner["setup"].eq(row["setup"])]
            rows.append(
                {
                    "test_year": int(test_year),
                    "test_period": "partial" if test_year == 2026 else "full",
                    "outer_train_year_min": int(fit["year"].min()),
                    "outer_train_year_max": int(fit["year"].max()),
                    "outer_train_rule": f"all labeled rows through {test_year - 1}",
                    "inner_validation_years": ",".join(
                        str(year)
                        for year in sorted(
                            setup_inner["inner_validation_year"].unique()
                        )
                    ),
                    "inner_fold_count": int(
                        setup_inner["inner_validation_year"].nunique()
                    ),
                    "inner_mean_auc": float(setup_inner["auc"].mean()),
                    "inner_mean_top_decile_precision": float(
                        setup_inner["top_decile_precision"].mean()
                    ),
                    "inner_mean_top_decile_excess": float(
                        setup_inner["top_decile_excess"].mean()
                    ),
                    "inner_positive_top_decile_years": int(
                        (setup_inner["top_decile_excess"] > 0).sum()
                    ),
                    **row,
                }
            )
    return pd.DataFrame(rows), skipped


def summarize(outer: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    periods = (
        ("full_years_2020_2025", outer["test_year"] <= 2025),
        ("including_partial_2026", outer["test_year"] <= 2026),
    )
    for period, mask in periods:
        selected = outer.loc[mask]
        for setup in active_model_names():
            model = selected.loc[selected["setup"].eq(setup)]
            if model.empty:
                continue
            rows.append(
                {
                    "period": period,
                    "setup": setup,
                    "years": int(model["test_year"].nunique()),
                    "mean_auc": float(model["auc"].mean()),
                    "median_auc": float(model["auc"].median()),
                    "auc_above_0_5_years": int((model["auc"] > 0.5).sum()),
                    "mean_top_decile_precision": float(
                        model["top_decile_precision"].mean()
                    ),
                    "mean_top_decile_excess": float(
                        model["top_decile_excess"].mean()
                    ),
                    "median_top_decile_excess": float(
                        model["top_decile_excess"].median()
                    ),
                    "positive_top_decile_years": int(
                        (model["top_decile_excess"] > 0).sum()
                    ),
                    "top_decile_excess_std": float(
                        model["top_decile_excess"].std(ddof=1)
                    ),
                }
            )
    return pd.DataFrame(rows)


def _pct(value: object) -> str:
    return "" if pd.isna(value) else f"{float(value) * 100:.2f}%"


def _number(value: object, digits: int = 4) -> str:
    return "" if pd.isna(value) else f"{float(value):.{digits}f}"


def _model_label(setup: str) -> str:
    labels = {
        "gaussian_nb_log1p": "Gaussian NB (log1p)",
        "gaussian_nb": "Gaussian NB (baseline)",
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


def write_html(
    outer: pd.DataFrame,
    summary: pd.DataFrame,
    skipped: list[dict[str, object]],
    path: Path,
) -> None:
    full = summary.loc[summary["period"].eq("full_years_2020_2025")].copy()
    full = full.sort_values(
        ["mean_top_decile_excess", "mean_auc"], ascending=False
    )
    summary_rows = []
    for rank, row in enumerate(full.itertuples(index=False), start=1):
        summary_rows.append(
            "<tr>"
            f"<td>{rank}</td><td>{html.escape(_model_label(row.setup))}</td>"
            f"<td class='num'>{_number(row.mean_auc)}</td>"
            f"<td class='num'>{row.auc_above_0_5_years}/{row.years}</td>"
            f"<td class='num'>{_pct(row.mean_top_decile_precision)}</td>"
            f"<td class='num'>{_pct(row.mean_top_decile_excess)}</td>"
            f"<td class='num'>{_pct(row.median_top_decile_excess)}</td>"
            f"<td class='num'>{row.positive_top_decile_years}/{row.years}</td>"
            "</tr>"
        )

    detail_rows = []
    for year in sorted(outer["test_year"].unique()):
        year_rows = outer.loc[outer["test_year"].eq(year)].copy()
        best_auc = year_rows["auc"].max()
        best_excess = year_rows["top_decile_excess"].max()
        head = year_rows.iloc[0]
        suffix = " (partial)" if year == 2026 else ""
        detail_rows.append(
            "<tr class='year'><th colspan='9'>"
            f"Test {year}{suffix}: train {int(head.outer_train_year_min)}-"
            f"{int(head.outer_train_year_max)}; inner validation "
            f"{html.escape(str(head.inner_validation_years))}</th></tr>"
        )
        for setup in active_model_names():
            row = year_rows.loc[year_rows["setup"].eq(setup)].iloc[0]
            auc_class = "best" if np.isclose(row.auc, best_auc) else ""
            excess_class = (
                "best"
                if np.isclose(row.top_decile_excess, best_excess)
                else "neg" if row.top_decile_excess < 0 else ""
            )
            detail_rows.append(
                "<tr>"
                f"<td>{html.escape(_model_label(setup))}</td>"
                f"<td class='num {auc_class}'>{_number(row.auc)}</td>"
                f"<td class='num'>{_pct(row.top_decile_precision)}</td>"
                f"<td class='num {excess_class}'>{_pct(row.top_decile_excess)}</td>"
                f"<td class='num'>{_number(row.inner_mean_auc)}</td>"
                f"<td class='num'>{_pct(row.inner_mean_top_decile_precision)}</td>"
                f"<td class='num'>{_pct(row.inner_mean_top_decile_excess)}</td>"
                f"<td class='num'>{row.inner_positive_top_decile_years}/"
                f"{row.inner_fold_count}</td>"
                f"<td class='num'>{int(row.evaluation_rows)}</td>"
                "</tr>"
            )

    skipped_text = (
        "None."
        if not skipped
        else html.escape("; ".join(f"{r['test_year']}: {r['reason']}" for r in skipped))
    )
    path.write_text(
        f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>All-Model Nested Walk-Forward 2020-2026</title>
<style>
:root{{--ink:#12243a;--muted:#5c6b7d;--line:#d5dde6;--paper:#fff;--bg:#f3f5f7;
--blue:#155b8f;--green:#0f775d;--red:#a33b32;--soft:#eaf1f6}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--ink);
font:15px/1.5 Arial,sans-serif}}main{{max-width:1380px;margin:auto;padding:38px 26px 70px}}
h1{{font-size:34px;margin:0 0 7px}}h2{{margin:34px 0 10px}}p{{max-width:1050px}}
.subtitle{{font-size:17px;color:var(--muted)}}.note{{background:var(--soft);
border-left:5px solid var(--blue);padding:15px 18px;margin:22px 0}}
.warning{{background:#fff5e8;border-left-color:#ae7418}}.table{{overflow-x:auto;
background:var(--paper);border:1px solid var(--line)}}table{{width:100%;border-collapse:collapse;
min-width:1020px}}th,td{{padding:9px 10px;border-bottom:1px solid #e6ebf0;text-align:left}}
th{{background:#e8edf2;font-size:13px}}.num{{text-align:right;white-space:nowrap;
font-variant-numeric:tabular-nums}}.year th{{background:#dce7ef;padding-top:13px}}
.best{{background:#dff2ea;color:var(--green);font-weight:bold}}.neg{{color:var(--red)}}
code{{background:#e7edf2;padding:2px 5px}}li{{margin:5px 0}}.small{{color:var(--muted);font-size:13px}}
</style></head><body><main>
<h1>All-Model Nested Walk-Forward, 2020-2026</h1>
<div class="subtitle">Every fixed model is trained through Y-1 and evaluated on
Y. Earlier inner folds describe historical stability; they do not choose which
outer models are shown.</div>
<div class="note"><b>Why this test matters:</b> it shows whether Gaussian NB's
top-tail performance appears across seven different market windows rather than
only as one five-year average. All models receive the same chronological outer
years and canonical labeled sample.</div>
<div class="note warning"><b>Limit:</b> 2020-2026 have already influenced model
development. Consistency across these years is useful retrospective robustness
evidence, but it cannot establish that one model will be better in every future
market. The 2026 period is partial.</div>

<h2>Six complete years: 2020-2025</h2>
<div class="table"><table><thead><tr><th>#</th><th>Model</th>
<th class="num">Mean AUC</th><th class="num">AUC &gt; .50</th>
<th class="num">Top precision</th><th class="num">Mean top excess</th>
<th class="num">Median top excess</th><th class="num">Positive years</th>
</tr></thead><tbody>{''.join(summary_rows)}</tbody></table></div>

<h2>Every model, every outer year</h2>
<p>Outer columns are the actual test-year results. Inner columns average all
feasible rolling validation folds before that outer year.</p>
<div class="table"><table><thead><tr><th>Model</th>
<th class="num">Outer AUC</th><th class="num">Outer top precision</th>
<th class="num">Outer top excess</th><th class="num">Inner AUC</th>
<th class="num">Inner top precision</th><th class="num">Inner top excess</th>
<th class="num">Inner positive</th><th class="num">Test rows</th>
</tr></thead><tbody>{''.join(detail_rows)}</tbody></table></div>

<h2>Exact protocol</h2>
<ol>
<li>Use canonical same-close event tables and official Cboe VIX.</li>
<li>For test year Y, fit each model on all labeled rows dated before Y,
including Y-1.</li>
<li>Score each model once on Y and calculate AUC, top-decile precision, and
mean top-decile SPY-excess return.</li>
<li>For context, repeat each model on earlier rolling train/validation folds.
No outer test result selects or removes a model.</li>
</ol>
<p class="small">Skipped years: {skipped_text} Inputs and database fingerprint
are recorded in <code>run_config.json</code>. Results are retrospective
development evidence.</p>
</main></body></html>""",
        encoding="utf-8",
    )


def main() -> None:
    args = build_parser().parse_args()
    output = Path(args.output_dir)
    if output.exists():
        raise SystemExit(f"refusing to overwrite existing output: {output}")

    events = load_combined_events(args)
    events = events.dropna(subset=[TARGET_COL, RETURN_COL]).copy()
    inner = build_inner_folds(
        events,
        end_test_year=args.end_test_year,
        min_inner_train_years=args.min_inner_train_years,
        top_tickers=args.top_tickers,
        top_names=args.top_names,
    )
    outer, skipped = run_outer_years(
        events,
        inner,
        start_test_year=args.start_test_year,
        end_test_year=args.end_test_year,
        min_inner_folds=args.min_inner_folds,
        top_tickers=args.top_tickers,
        top_names=args.top_names,
    )
    if outer.empty:
        raise RuntimeError(f"no outer results produced; skipped={skipped}")
    summary = summarize(outer)

    output.mkdir(parents=True)
    for frame in (inner, outer, summary):
        frame["historical_table"] = args.historical_table
        frame["live_table"] = args.live_table
        frame["vix_table"] = args.vix_table
        frame["active_feature_variant"] = args.active_feature_variant
    inner.to_csv(output / "all_models_inner_folds.csv", index=False)
    outer.to_csv(output / "all_models_outer_yearly.csv", index=False)
    summary.to_csv(output / "all_models_summary.csv", index=False)
    write_html(
        outer,
        summary,
        skipped,
        output / "all_models_nested_walkforward.html",
    )
    stamp = run_stamp(
        tables={
            "historical": args.historical_table,
            "live": args.live_table,
            "vix": args.vix_table,
        },
        db_path=args.db_path,
        extra={
            "protocol": "all-model nested expanding-window comparison",
            "start_test_year": args.start_test_year,
            "end_test_year": args.end_test_year,
            "min_inner_train_years": args.min_inner_train_years,
            "min_inner_folds": args.min_inner_folds,
            "outer_fit_rule": "all labeled rows through Y-1",
            "setups": active_model_names(),
            "active_feature_variant": args.active_feature_variant,
            "skipped": skipped,
            "warning": (
                "2020-2026 are retrospective development years; "
                "2026 is partial"
            ),
        },
    )
    write_run_stamp(output / "run_config.json", stamp)
    print(
        {
            "output_dir": str(output),
            "models": active_model_names(),
            "outer_years": sorted(outer["test_year"].unique().tolist()),
            "outer_rows": int(len(outer)),
            "inner_rows": int(len(inner)),
            "skipped": skipped,
        }
    )


if __name__ == "__main__":
    main()
