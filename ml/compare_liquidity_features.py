"""Pre-registered liquidity-block audit and nested GNB comparison.

Candidate features:
  - log1p of 20-session average daily dollar volume (close * volume);
  - disclosed trade-size midpoint divided by that ADV20.

Both are computed strictly from completed sessions before event ``entry_date``.
The pre-check uses only the earliest outer training window (through 2020). If
either candidate has |Pearson rho| >= 0.60 with an existing numeric feature,
the driver writes the audit and stops before model fitting. Otherwise it runs a
fixed comparison over the requested test years plus validation-only nested selection between plain
log1p GNB and log1p GNB + liquidity.
"""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.naive_bayes import GaussianNB

from ml_core.datasets import load_combined_events, split_year_with_buckets
from ml_core.feature_config import BASE_NUMERIC_COLS, MOMENTUM_SEPARATE_COLS
from ml_core.liquidity_features import (
    ADV20_COL,
    LIQUIDITY_FEATURE_COLS,
    LOG_ADV20_COL,
    SIZE_TO_ADV20_COL,
    build_liquidity_gnb_design_matrices,
    enrich_liquidity_features,
)
from ml_core.metrics import evaluate
from ml_core.models import score_model
from nested_walkforward_selection import (
    MIN_INNER_FOLDS,
    MIN_INNER_TRAIN_YEARS,
    _prepare,
    aggregate_folds,
    feasible_inner_validation_years,
    select_index,
)


TARGET_COL = "label_excess_20d"
RETURN_COL = "excess_return_20d"
CORRELATION_LIMIT = 0.60
PRECHECK_TRAIN_END_YEAR = 2020
SETUPS = (("log1p_control", False), ("log1p_liquidity", True))


def correlation_audit(events: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, object]]:
    """Candidate-vs-existing Pearson correlations on the earliest train only."""
    training = events[events["year"] <= PRECHECK_TRAIN_END_YEAR]
    existing = list(dict.fromkeys([*BASE_NUMERIC_COLS, *MOMENTUM_SEPARATE_COLS]))
    rows: list[dict[str, object]] = []
    for candidate in LIQUIDITY_FEATURE_COLS:
        for feature in existing:
            pair = training[[candidate, feature]].apply(
                pd.to_numeric, errors="coerce"
            ).dropna()
            correlation = (
                float(pair[candidate].corr(pair[feature]))
                if len(pair) >= 3
                and pair[candidate].nunique() > 1
                and pair[feature].nunique() > 1
                else float("nan")
            )
            rows.append(
                {
                    "candidate_feature": candidate,
                    "existing_feature": feature,
                    "n": int(len(pair)),
                    "pearson_r": correlation,
                    "abs_pearson_r": abs(correlation)
                    if np.isfinite(correlation)
                    else float("nan"),
                }
            )
    audit = pd.DataFrame(rows).sort_values(
        ["candidate_feature", "abs_pearson_r"], ascending=[True, False]
    )
    finite = audit["abs_pearson_r"].dropna()
    maximum = float(finite.max()) if not finite.empty else float("nan")
    strongest = audit.loc[audit["abs_pearson_r"].idxmax()] if not finite.empty else None
    summary = {
        "training_end_year": PRECHECK_TRAIN_END_YEAR,
        "training_rows": int(len(training)),
        "correlation_limit": CORRELATION_LIMIT,
        "max_abs_pearson_r": maximum,
        "strongest_candidate_feature": strongest["candidate_feature"]
        if strongest is not None
        else "",
        "strongest_existing_feature": strongest["existing_feature"]
        if strongest is not None
        else "",
        "passed": bool(np.isfinite(maximum) and maximum < CORRELATION_LIMIT),
    }
    return audit, summary


def coverage_summary(events: pd.DataFrame) -> pd.DataFrame:
    """Coverage and scale diagnostics by row source and filing year."""
    rows: list[dict[str, object]] = []
    for (source, year), group in events.groupby(["row_source", "year"]):
        complete = group[list(LIQUIDITY_FEATURE_COLS)].notna().all(axis=1)
        adv = pd.to_numeric(group[ADV20_COL], errors="coerce")
        ratio = pd.to_numeric(group[SIZE_TO_ADV20_COL], errors="coerce")
        rows.append(
            {
                "row_source": source,
                "year": int(year),
                "rows": int(len(group)),
                "complete_rows": int(complete.sum()),
                "coverage": float(complete.mean()),
                "median_adv20_usd": float(adv.median()),
                "median_size_to_adv20": float(ratio.median()),
                "p95_size_to_adv20": float(ratio.quantile(0.95)),
            }
        )
    return pd.DataFrame(rows)


def _fit_and_score(
    fit: pd.DataFrame,
    evaluation: pd.DataFrame,
    *,
    include_liquidity: bool,
) -> tuple[dict[str, object], int]:
    fit_x, eval_x, _duplicate, names = build_liquidity_gnb_design_matrices(
        fit, evaluation, evaluation, include_liquidity=include_liquidity
    )
    model = GaussianNB().fit(fit_x, fit[TARGET_COL].to_numpy(dtype=int))
    scores = score_model(model, eval_x)
    return (
        evaluate(
            evaluation,
            scores,
            target_col=TARGET_COL,
            return_col=RETURN_COL,
        ),
        len(names),
    )


def run_fixed(
    events: pd.DataFrame,
    *,
    start_test_year: int,
    end_test_year: int,
    top_tickers: int,
    top_names: int,
) -> pd.DataFrame:
    """Every setup on every standard Y-2/Y-1/Y test split."""
    rows: list[dict[str, object]] = []
    for year in range(start_test_year, end_test_year + 1):
        split = split_year_with_buckets(
            events, year, top_tickers=top_tickers, top_names=top_names
        )
        if split is None:
            continue
        train, validation, test = split
        for setup, include_liquidity in SETUPS:
            val_metrics, feature_count = _fit_and_score(
                train, validation, include_liquidity=include_liquidity
            )
            test_metrics, _ = _fit_and_score(
                train, test, include_liquidity=include_liquidity
            )
            rows.append(
                {
                    "test_year": int(year),
                    "setup": setup,
                    "feature_count": int(feature_count),
                    "train_rows": int(len(train)),
                    "validation_rows": int(len(validation)),
                    "test_rows": int(len(test)),
                    "validation_auc": val_metrics["auc"],
                    "validation_top_decile_precision": val_metrics[
                        "precision_top_decile"
                    ],
                    "validation_top_decile_excess": val_metrics[
                        "mean_return_top_decile"
                    ],
                    "test_auc": test_metrics["auc"],
                    "test_top_decile_precision": test_metrics[
                        "precision_top_decile"
                    ],
                    "test_top_decile_excess": test_metrics[
                        "mean_return_top_decile"
                    ],
                }
            )
    return pd.DataFrame(rows)


def summarize_fixed(fixed: pd.DataFrame) -> pd.DataFrame:
    summary = (
        fixed.groupby("setup", sort=False)
        .agg(
            years=("test_year", "nunique"),
            mean_test_auc=("test_auc", "mean"),
            mean_test_top_decile_precision=("test_top_decile_precision", "mean"),
            mean_test_top_decile_excess=("test_top_decile_excess", "mean"),
            positive_test_years=(
                "test_top_decile_excess",
                lambda values: int((values > 0).sum()),
            ),
        )
        .reset_index()
    )
    control = summary.set_index("setup").loc["log1p_control"]
    for metric in (
        "mean_test_auc",
        "mean_test_top_decile_precision",
        "mean_test_top_decile_excess",
    ):
        summary[f"delta_{metric}_vs_control"] = summary[metric] - control[metric]
    return summary


def run_nested(
    events: pd.DataFrame,
    *,
    start_test_year: int,
    end_test_year: int,
    top_tickers: int,
    top_names: int,
    min_inner_folds: int,
    min_inner_train_years: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Validation-only selection between control and liquidity candidates."""
    years = events["year"]
    candidate_rows: list[dict[str, object]] = []
    fold_rows: list[dict[str, object]] = []
    for outer_year in range(start_test_year, end_test_year + 1):
        inner_years = feasible_inner_validation_years(
            years.unique(),
            outer_year,
            min_train_years=min_inner_train_years,
        )
        if len(inner_years) < min_inner_folds or events[years == outer_year].empty:
            continue
        per_setup: dict[str, list[dict[str, object]]] = {
            setup: [] for setup, _include in SETUPS
        }
        for validation_year in inner_years:
            split = _prepare(
                events,
                years <= validation_year - 1,
                years == validation_year,
                top_tickers=top_tickers,
                top_names=top_names,
            )
            if split is None:
                continue
            inner_train, inner_validation = split
            for setup, include_liquidity in SETUPS:
                metrics, feature_count = _fit_and_score(
                    inner_train,
                    inner_validation,
                    include_liquidity=include_liquidity,
                )
                per_setup[setup].append(metrics)
                fold_rows.append(
                    {
                        "outer_test_year": int(outer_year),
                        "inner_validation_year": int(validation_year),
                        "setup": setup,
                        "feature_count": int(feature_count),
                        "inner_train_rows": int(len(inner_train)),
                        "inner_validation_rows": int(len(inner_validation)),
                        "val_auc": metrics["auc"],
                        "val_top_decile_precision": metrics[
                            "precision_top_decile"
                        ],
                        "val_top_decile_excess": metrics[
                            "mean_return_top_decile"
                        ],
                    }
                )
        outer_candidates: list[dict[str, object]] = []
        for setup, _include_liquidity in SETUPS:
            outer_candidates.append(
                {
                    "outer_test_year": int(outer_year),
                    "setup": setup,
                    **aggregate_folds(per_setup[setup]),
                    "selected": False,
                    "test_auc": np.nan,
                    "test_top_decile_precision": np.nan,
                    "test_top_decile_excess": np.nan,
                }
            )
        chosen_index = select_index(outer_candidates)
        outer_candidates[chosen_index]["selected"] = True
        chosen_setup = outer_candidates[chosen_index]["setup"]
        chosen_include = dict(SETUPS)[chosen_setup]
        outer_split = _prepare(
            events,
            years < outer_year,
            years == outer_year,
            top_tickers=top_tickers,
            top_names=top_names,
        )
        if outer_split is None:
            continue
        outer_fit, outer_test = outer_split
        test_metrics, feature_count = _fit_and_score(
            outer_fit, outer_test, include_liquidity=chosen_include
        )
        outer_candidates[chosen_index].update(
            {
                "feature_count": int(feature_count),
                "test_auc": test_metrics["auc"],
                "test_top_decile_precision": test_metrics["precision_top_decile"],
                "test_top_decile_excess": test_metrics["mean_return_top_decile"],
            }
        )
        candidate_rows.extend(outer_candidates)
    return pd.DataFrame(fold_rows), pd.DataFrame(candidate_rows)


def _pct(value: object, digits: int = 2) -> str:
    return "" if value is None or pd.isna(value) else f"{float(value) * 100:.{digits}f}%"


def build_html(
    coverage: pd.DataFrame,
    correlations: pd.DataFrame,
    correlation_summary: dict[str, object],
    fixed: pd.DataFrame,
    fixed_summary: pd.DataFrame,
    nested_candidates: pd.DataFrame,
) -> str:
    coverage_rows = "".join(
        f"<tr><td>{html.escape(str(row.row_source))}</td><td>{int(row.year)}</td>"
        f"<td class='num'>{int(row.rows)}</td><td class='num'>{_pct(row.coverage)}</td>"
        f"<td class='num'>{row.median_adv20_usd:,.0f}</td>"
        f"<td class='num'>{_pct(row.median_size_to_adv20, 4)}</td>"
        f"<td class='num'>{_pct(row.p95_size_to_adv20, 4)}</td></tr>"
        for row in coverage.itertuples(index=False)
    )
    strongest = correlations.sort_values("abs_pearson_r", ascending=False).head(10)
    correlation_rows = "".join(
        f"<tr><td><code>{html.escape(str(row.candidate_feature))}</code></td>"
        f"<td><code>{html.escape(str(row.existing_feature))}</code></td>"
        f"<td class='num'>{int(row.n)}</td><td class='num'>{row.pearson_r:.3f}</td></tr>"
        for row in strongest.itertuples(index=False)
    )
    fixed_rows = "".join(
        f"<tr><td><code>{html.escape(str(row.setup))}</code></td>"
        f"<td class='num'>{row.mean_test_auc:.4f}</td>"
        f"<td class='num'>{_pct(row.mean_test_top_decile_precision)}</td>"
        f"<td class='num'>{_pct(row.mean_test_top_decile_excess)}</td>"
        f"<td class='num'>{int(row.positive_test_years)}/{int(row.years)}</td></tr>"
        for row in fixed_summary.itertuples(index=False)
    ) if not fixed_summary.empty else ""
    selected = nested_candidates[nested_candidates["selected"]] if not nested_candidates.empty else nested_candidates
    nested_rows = "".join(
        f"<tr><td>{int(row.outer_test_year)}</td><td><code>{html.escape(str(row.setup))}</code></td>"
        f"<td class='num'>{_pct(row.mean_val_top_decile_excess)}</td>"
        f"<td class='num'>{row.mean_val_auc:.4f}</td>"
        f"<td class='num'>{_pct(row.test_top_decile_excess)}</td>"
        f"<td class='num'>{row.test_auc:.4f}</td></tr>"
        for row in selected.itertuples(index=False)
    ) if not selected.empty else ""
    passed = bool(correlation_summary["passed"])
    status = (
        "Pre-check passed; model comparison completed."
        if passed
        else "Pre-check failed; model fitting was stopped as registered."
    )
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Liquidity feature block</title>
<style>:root{{--bg:#f4f6f9;--paper:#fff;--ink:#16212b;--muted:#5b6b7b;--line:#dce3ec;--head:#e9eef5;--warn:#fff4d8;--warnline:#c69b2d}}*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--ink);font-family:"Segoe UI",Arial,sans-serif;line-height:1.5}}main{{max-width:1120px;margin:auto;padding:34px 22px 64px}}h1{{font-size:25px;margin:0}}h2{{font-size:18px;margin:28px 0 8px}}p{{max-width:980px;color:#33414f}}.sub{{color:var(--muted)}}.note{{background:var(--warn);border:1px solid var(--warnline);border-left:5px solid var(--warnline);padding:12px 16px;margin:16px 0}}table{{width:100%;border-collapse:collapse;background:var(--paper);border:1px solid var(--line);font-size:12.5px}}th,td{{padding:7px 8px;border-bottom:1px solid var(--line);text-align:left;white-space:nowrap}}th{{background:var(--head)}}td.num,th.num{{text-align:right;font-variant-numeric:tabular-nums}}code{{background:#edf1f6;padding:1px 5px}}</style></head><body><main>
<h1>Liquidity block: ADV20 and disclosed-size ratio</h1><p class="sub">Plain log1p GNB control versus the same setup plus two point-in-time liquidity features</p>
<div class="note"><b>{status}</b> Maximum training-only |rho| is {float(correlation_summary['max_abs_pearson_r']):.3f} against the registered 0.60 limit. Strongest pair: <code>{html.escape(str(correlation_summary['strongest_candidate_feature']))}</code> vs <code>{html.escape(str(correlation_summary['strongest_existing_feature']))}</code>.</div>
<h2>Construction</h2><p>ADV20 is mean daily <code>close × volume</code> over exactly 20 valid stock sessions strictly before <code>entry_date</code>. Features are <code>{LOG_ADV20_COL}</code> and <code>{SIZE_TO_ADV20_COL}</code>. Entry-day close and volume are excluded. Historical events use normalized ticker; live events use security ID.</p>
<h2>Coverage</h2><table><thead><tr><th>Source</th><th>Year</th><th class="num">Rows</th><th class="num">Coverage</th><th class="num">Median ADV20 EUR</th><th class="num">Median size/ADV</th><th class="num">P95 size/ADV</th></tr></thead><tbody>{coverage_rows}</tbody></table>
<h2>Strongest training-only correlations</h2><table><thead><tr><th>Candidate</th><th>Existing feature</th><th class="num">n</th><th class="num">Pearson r</th></tr></thead><tbody>{correlation_rows}</tbody></table>
<h2>Fixed walk-forward means, 2022&ndash;2026</h2><table><thead><tr><th>Setup</th><th class="num">AUC</th><th class="num">Top-decile precision</th><th class="num">Top-decile excess</th><th class="num">Positive years</th></tr></thead><tbody>{fixed_rows}</tbody></table>
<h2>Validation-selected nested result</h2><table><thead><tr><th>Outer year</th><th>Selected setup</th><th class="num">Inner excess</th><th class="num">Inner AUC</th><th class="num">Outer excess</th><th class="num">Outer AUC</th></tr></thead><tbody>{nested_rows}</tbody></table>
<div class="note"><b>Caveats:</b> retrospective 2022&ndash;2026 development evidence; adjusted-close/volume compatibility depends on source conventions; missing liquidity is train-mean imputed without a missingness flag; no portfolio test; no causal small-cap claim; multiple-testing family includes this council slot. The block is killed if it fails the correlation pre-check or does not improve inner-fold top-decile excess.</div>
</main></body></html>"""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Audit and compare the fixed liquidity block.")
    parser.add_argument("--db-path", default="data/ptr.db")
    parser.add_argument("--historical-table", default="ml_baseline_events_spycandidate")
    parser.add_argument("--live-table", default="ml_live_events_spyclean")
    parser.add_argument("--start-test-year", type=int, default=2020)
    parser.add_argument("--end-test-year", type=int, default=2025)
    parser.add_argument("--top-tickers", type=int, default=100)
    parser.add_argument("--top-names", type=int, default=50)
    parser.add_argument("--min-inner-folds", type=int, default=MIN_INNER_FOLDS)
    parser.add_argument("--min-inner-train-years", type=int, default=MIN_INNER_TRAIN_YEARS)
    parser.add_argument("--output-dir", default="generated_results/liquidity_block")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    output_dir = Path(args.output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise SystemExit(f"refusing to overwrite non-empty result directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    events = load_combined_events(SimpleNamespace(
        db_path=args.db_path,
        historical_table=args.historical_table,
        live_table=args.live_table,
    ))
    events = enrich_liquidity_features(events, db_path=args.db_path)
    coverage = coverage_summary(events)
    correlations, correlation_summary = correlation_audit(events)
    coverage.to_csv(output_dir / "liquidity_coverage.csv", index=False)
    correlations.to_csv(output_dir / "liquidity_correlations.csv", index=False)
    (output_dir / "liquidity_correlation_summary.json").write_text(
        json.dumps(correlation_summary, indent=2), encoding="utf-8"
    )

    fixed = pd.DataFrame()
    fixed_summary = pd.DataFrame()
    nested_folds = pd.DataFrame()
    nested_candidates = pd.DataFrame()
    if correlation_summary["passed"]:
        fixed = run_fixed(
            events,
            start_test_year=args.start_test_year,
            end_test_year=args.end_test_year,
            top_tickers=args.top_tickers,
            top_names=args.top_names,
        )
        fixed_summary = summarize_fixed(fixed)
        nested_folds, nested_candidates = run_nested(
            events,
            start_test_year=args.start_test_year,
            end_test_year=args.end_test_year,
            top_tickers=args.top_tickers,
            top_names=args.top_names,
            min_inner_folds=args.min_inner_folds,
            min_inner_train_years=args.min_inner_train_years,
        )
        fixed.to_csv(output_dir / "liquidity_fixed_yearly.csv", index=False)
        fixed_summary.to_csv(output_dir / "liquidity_fixed_summary.csv", index=False)
        nested_folds.to_csv(output_dir / "liquidity_nested_folds.csv", index=False)
        nested_candidates.to_csv(
            output_dir / "liquidity_nested_candidates.csv", index=False
        )

    (output_dir / "liquidity_block.html").write_text(
        build_html(
            coverage,
            correlations,
            correlation_summary,
            fixed,
            fixed_summary,
            nested_candidates,
        ),
        encoding="utf-8",
    )
    print(json.dumps({
        "status": "comparison_complete" if correlation_summary["passed"] else "killed_by_correlation_precheck",
        "correlation_precheck": correlation_summary,
        "coverage_rows": int(len(coverage)),
        "fixed_summary": fixed_summary.round(6).to_dict("records") if not fixed_summary.empty else [],
        "selected_by_outer_year": (
            nested_candidates[nested_candidates["selected"]][["outer_test_year", "setup"]]
            .set_index("outer_test_year")["setup"].to_dict()
            if not nested_candidates.empty
            else {}
        ),
        "output_dir": str(output_dir),
    }, indent=2))


if __name__ == "__main__":
    main()
