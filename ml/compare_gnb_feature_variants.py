"""Compare baseline and engineered GaussianNB feature variants.

This retrospective experiment produces three related comparisons over the
requested test years without changing the default model pipeline:

1. Fixed yearly walk-forward:
   train through Y-2, validate on Y-1, test on Y. Every GNB variant is scored
   on every year using the same split.
2. Fixed-capital portfolio:
   the same fitted models use validation-score q90/q95 thresholds and trade
   test year Y under the shared next-close, 20-session, cash-constrained
   simulator.
3. Nested rolling-origin selection:
   for each outer year Y, choose one GNB variant using only aggregated inner
   validation folds before Y, refit the chosen variant on all rows before Y,
   and score Y once. A companion portfolio uses the selected variant under the
   fixed train<=Y-2 / validation=Y-1 score-threshold protocol so its score
   scale and thresholds come from the same fitted model.

The engineered feature choices were informed by retrospective analysis of the
available data, so the outer-year results are model-development evidence, not
an untouched prospective holdout.
"""
import argparse
import html
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.naive_bayes import GaussianNB

from ml_core.datasets import load_combined_events, split_year_with_buckets
from ml_core.event_frame import add_derived_match_flags, apply_training_buckets
from ml_core.gnb_features import (
    GNB_ALL_VARIANTS,
    GNB_RANK_ENSEMBLE_VARIANTS,
    GNB_SCORE_ENSEMBLE_COMPONENTS,
    GNB_VARIANTS,
    build_gnb_design_matrices,
)
from ml_core.metrics import evaluate
from ml_core.models import score_model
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


def _reference_percentiles(
    reference_scores: np.ndarray,
    scores: np.ndarray,
) -> np.ndarray:
    """Map scores to an empirical CDF fitted only on prior reference scores."""
    reference = np.asarray(reference_scores, dtype=float)
    values = np.asarray(scores, dtype=float)
    if reference.ndim != 1 or values.ndim != 1:
        raise ValueError("reference percentile inputs must be one-dimensional")
    finite_reference = np.sort(reference[np.isfinite(reference)])
    if finite_reference.size == 0:
        raise ValueError("reference scores contain no finite values")
    if not np.isfinite(values).all():
        raise ValueError("scores to transform must be finite")
    return np.searchsorted(finite_reference, values, side="right") / finite_reference.size


def _gnb_log_odds(model: GaussianNB, matrix: np.ndarray) -> np.ndarray:
    """Stable GNB ranking score that preserves information hidden by p=1 ties."""
    log_probability = model.predict_log_proba(matrix)
    if log_probability.shape[1] != 2:
        raise ValueError("GNB score ensembles require binary classification")
    scores = log_probability[:, 1] - log_probability[:, 0]
    if not np.isfinite(scores).all():
        raise ValueError("GNB log-odds contain non-finite values")
    return scores


def _fit_component_score_sets(
    variant: str,
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Fit one matrix variant and return train/validation/test log-odds."""
    if variant in GNB_SCORE_ENSEMBLE_COMPONENTS:
        raise ValueError("score ensembles cannot be nested as components")
    train_x, val_x, test_x, names = build_gnb_design_matrices(
        train, validation, test, variant=variant
    )
    model = GaussianNB()
    model.fit(train_x, train[TARGET_COL].to_numpy(dtype=int))
    return (
        _gnb_log_odds(model, train_x),
        _gnb_log_odds(model, val_x),
        _gnb_log_odds(model, test_x),
        len(names),
    )


def _rank_ensemble_scores(
    component_results: list[tuple[np.ndarray, np.ndarray, np.ndarray, int]],
) -> tuple[np.ndarray, np.ndarray]:
    """Average component percentiles using each training score distribution."""
    validation_ranks = [
        _reference_percentiles(train_scores, validation_scores)
        for train_scores, validation_scores, _test_scores, _count in component_results
    ]
    test_ranks = [
        _reference_percentiles(train_scores, test_scores)
        for train_scores, _validation_scores, test_scores, _count in component_results
    ]
    return (
        np.mean(np.vstack(validation_ranks), axis=0),
        np.mean(np.vstack(test_ranks), axis=0),
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compare baseline and engineered GaussianNB features."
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
    parser.add_argument(
        "--portfolio-hold-days",
        type=int,
        default=20,
        help="Portfolio selling horizon in trading sessions. Signals, scores, and "
        "thresholds stay identical (20d-label model); only the exit is deferred. "
        "Values above 20 drop the most recent signals lacking future prices.",
    )
    parser.add_argument("--top-tickers", type=int, default=100)
    parser.add_argument("--top-names", type=int, default=50)
    parser.add_argument(
        "--variants",
        nargs="+",
        choices=GNB_ALL_VARIANTS,
        default=list(GNB_VARIANTS),
        help="GNB variants to compare. Include baseline for baseline deltas.",
    )
    parser.add_argument(
        "--output-dir",
        default="generated_results/gnb_feature_comparison_zero_flags",
    )
    return parser


def _two_way_split(
    events: pd.DataFrame,
    fit_mask: pd.Series,
    eval_mask: pd.Series,
    *,
    top_tickers: int,
    top_names: int,
) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    fit = events[fit_mask].copy()
    evaluation = events[eval_mask].copy()
    if fit.empty or evaluation.empty:
        return None
    fit, evaluation, _ = apply_training_buckets(
        fit,
        evaluation,
        evaluation,
        top_tickers=top_tickers,
        top_names=top_names,
    )
    return add_derived_match_flags(fit), add_derived_match_flags(evaluation)


def _fit_two_way(
    variant: str,
    fit: pd.DataFrame,
    evaluation: pd.DataFrame,
) -> tuple[np.ndarray, dict[str, object], int]:
    components = GNB_SCORE_ENSEMBLE_COMPONENTS.get(variant)
    if components:
        if variant in GNB_RANK_ENSEMBLE_VARIANTS:
            component_results = [
                _fit_component_score_sets(
                    component, fit, evaluation, evaluation
                )
                for component in components
            ]
            scores, _duplicate_scores = _rank_ensemble_scores(component_results)
            metrics = evaluate(
                evaluation,
                scores,
                target_col=TARGET_COL,
                return_col=RETURN_COL,
            )
            return scores, metrics, sum(result[3] for result in component_results)

        component_results = [
            _fit_two_way(component, fit, evaluation)
            for component in components
        ]
        scores = np.mean(
            np.vstack([result[0] for result in component_results]),
            axis=0,
        )
        metrics = evaluate(
            evaluation,
            scores,
            target_col=TARGET_COL,
            return_col=RETURN_COL,
        )
        return scores, metrics, sum(result[2] for result in component_results)

    fit_x, eval_x, _duplicate, names = build_gnb_design_matrices(
        fit, evaluation, evaluation, variant=variant
    )
    model = GaussianNB()
    model.fit(fit_x, fit[TARGET_COL].to_numpy(dtype=int))
    scores = score_model(model, eval_x)
    metrics = evaluate(
        evaluation,
        scores,
        target_col=TARGET_COL,
        return_col=RETURN_COL,
    )
    return scores, metrics, len(names)


def _fit_three_way(
    variant: str,
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, dict[str, object], dict[str, object], int]:
    components = GNB_SCORE_ENSEMBLE_COMPONENTS.get(variant)
    if components:
        if variant in GNB_RANK_ENSEMBLE_VARIANTS:
            component_results = [
                _fit_component_score_sets(
                    component, train, validation, test
                )
                for component in components
            ]
            val_scores, test_scores = _rank_ensemble_scores(component_results)
            val_metrics = evaluate(
                validation,
                val_scores,
                target_col=TARGET_COL,
                return_col=RETURN_COL,
            )
            test_metrics = evaluate(
                test,
                test_scores,
                target_col=TARGET_COL,
                return_col=RETURN_COL,
            )
            return (
                val_scores,
                test_scores,
                val_metrics,
                test_metrics,
                sum(result[3] for result in component_results),
            )

        component_results = [
            _fit_three_way(component, train, validation, test)
            for component in components
        ]
        val_scores = np.mean(
            np.vstack([result[0] for result in component_results]),
            axis=0,
        )
        test_scores = np.mean(
            np.vstack([result[1] for result in component_results]),
            axis=0,
        )
        val_metrics = evaluate(
            validation,
            val_scores,
            target_col=TARGET_COL,
            return_col=RETURN_COL,
        )
        test_metrics = evaluate(
            test,
            test_scores,
            target_col=TARGET_COL,
            return_col=RETURN_COL,
        )
        return (
            val_scores,
            test_scores,
            val_metrics,
            test_metrics,
            sum(result[4] for result in component_results),
        )

    train_x, val_x, test_x, names = build_gnb_design_matrices(
        train, validation, test, variant=variant
    )
    model = GaussianNB()
    model.fit(train_x, train[TARGET_COL].to_numpy(dtype=int))
    val_scores = score_model(model, val_x)
    test_scores = score_model(model, test_x)
    val_metrics = evaluate(
        validation,
        val_scores,
        target_col=TARGET_COL,
        return_col=RETURN_COL,
    )
    test_metrics = evaluate(
        test,
        test_scores,
        target_col=TARGET_COL,
        return_col=RETURN_COL,
    )
    return val_scores, test_scores, val_metrics, test_metrics, len(names)


def run_fixed_comparison(
    events: pd.DataFrame,
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    variants = tuple(args.variants)
    metric_rows: list[dict[str, object]] = []
    portfolio_rows: list[dict[str, object]] = []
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
        for variant in variants:
            val_scores, test_scores, val_metrics, test_metrics, feature_count = _fit_three_way(
                variant, train, validation, test
            )
            for split_name, metrics in (("validation", val_metrics), ("test", test_metrics)):
                metric_rows.append(
                    {
                        "test_year": int(test_year),
                        "variant": variant,
                        "split": split_name,
                        "feature_count": int(feature_count),
                        "train_rows": int(len(train)),
                        "validation_rows": int(len(validation)),
                        "test_rows": int(len(test)),
                        **metrics,
                    }
                )
            portfolio = simulate_fixed_capital(
                db_path=args.db_path,
                test=test,
                test_scores=test_scores,
                q90=float(pd.Series(val_scores).quantile(0.90)),
                q95=float(pd.Series(val_scores).quantile(0.95)),
                capital=args.capital,
                p90_notional=args.p90_notional,
                p95_notional=args.p95_notional,
                hold_days=args.portfolio_hold_days,
            )
            portfolio_rows.append(
                {
                    "test_year": int(test_year),
                    "variant": variant,
                    "feature_count": int(feature_count),
                    "validation_auc": val_metrics["auc"],
                    "validation_top_decile_precision": val_metrics["precision_top_decile"],
                    "validation_top_decile_excess": val_metrics["mean_return_top_decile"],
                    "test_auc": test_metrics["auc"],
                    "test_top_decile_precision": test_metrics["precision_top_decile"],
                    "test_top_decile_excess": test_metrics["mean_return_top_decile"],
                    **portfolio,
                }
            )
    if not portfolio_rows:
        raise SystemExit("No fixed GNB comparison rows were produced.")
    return pd.DataFrame(metric_rows), pd.DataFrame(portfolio_rows)


def run_nested_comparison(
    events: pd.DataFrame,
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    variants = tuple(args.variants)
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
        if len(inner_years) < args.min_inner_folds or events[years == outer_year].empty:
            continue

        per_variant: dict[str, list[dict[str, object]]] = {
            variant: [] for variant in variants
        }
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
            for variant in variants:
                _scores, metrics, feature_count = _fit_two_way(
                    variant, inner_train, inner_validation
                )
                per_variant[variant].append(metrics)
                fold_rows.append(
                    {
                        "outer_test_year": int(outer_year),
                        "variant": variant,
                        "inner_train_year_min": int(inner_train["year"].min()),
                        "inner_train_year_max": int(inner_train["year"].max()),
                        "inner_validation_year": int(validation_year),
                        "feature_count": int(feature_count),
                        "val_auc": metrics["auc"],
                        "val_top_decile_precision": metrics["precision_top_decile"],
                        "val_top_decile_excess": metrics["mean_return_top_decile"],
                    }
                )

        year_candidates: list[dict[str, object]] = []
        for variant in variants:
            row = {
                "outer_test_year": int(outer_year),
                "variant": variant,
                "inner_validation_years": ",".join(str(year) for year in inner_years),
                **aggregate_folds(per_variant[variant]),
                "selected": False,
                "test_auc": np.nan,
                "test_top_decile_precision": np.nan,
                "test_top_decile_excess": np.nan,
            }
            year_candidates.append(row)

        chosen_index = select_index(year_candidates)
        chosen = year_candidates[chosen_index]
        chosen["selected"] = True
        variant = str(chosen["variant"])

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
        _test_scores, test_metrics, feature_count = _fit_two_way(
            variant, refit, outer_test
        )
        _baseline_scores, baseline_test_metrics, baseline_feature_count = _fit_two_way(
            "baseline", refit, outer_test
        )
        chosen["feature_count"] = int(feature_count)
        chosen["test_auc"] = test_metrics["auc"]
        chosen["test_top_decile_precision"] = test_metrics["precision_top_decile"]
        chosen["test_top_decile_excess"] = test_metrics["mean_return_top_decile"]

        # Portfolio scores and validation thresholds come from one model fit on
        # train<=Y-2. Variant selection may use Y-1 outcomes, but outer-test
        # outcomes are never used.
        fixed_split = split_year_with_buckets(
            events,
            outer_year,
            top_tickers=args.top_tickers,
            top_names=args.top_names,
        )
        if fixed_split is None:
            raise RuntimeError(f"fixed split unexpectedly empty for {outer_year}")
        train, validation, test = fixed_split
        val_scores, test_scores, val_metrics, fixed_test_metrics, _ = _fit_three_way(
            variant, train, validation, test
        )
        portfolio = simulate_fixed_capital(
            db_path=args.db_path,
            test=test,
            test_scores=test_scores,
            q90=float(pd.Series(val_scores).quantile(0.90)),
            q95=float(pd.Series(val_scores).quantile(0.95)),
            capital=args.capital,
            p90_notional=args.p90_notional,
            p95_notional=args.p95_notional,
            hold_days=args.portfolio_hold_days,
        )
        selected_rows.append(
            {
                "outer_test_year": int(outer_year),
                "selected_variant": variant,
                "inner_validation_years": chosen["inner_validation_years"],
                "n_inner_folds": chosen["n_inner_folds"],
                "mean_val_auc": chosen["mean_val_auc"],
                "mean_val_top_decile_excess": chosen["mean_val_top_decile_excess"],
                "nested_refit_test_auc": chosen["test_auc"],
                "nested_refit_test_top_decile_precision": chosen["test_top_decile_precision"],
                "nested_refit_test_top_decile_excess": chosen["test_top_decile_excess"],
                "baseline_refit_feature_count": int(baseline_feature_count),
                "baseline_refit_test_auc": baseline_test_metrics["auc"],
                "baseline_refit_test_top_decile_precision": baseline_test_metrics[
                    "precision_top_decile"
                ],
                "baseline_refit_test_top_decile_excess": baseline_test_metrics[
                    "mean_return_top_decile"
                ],
                "portfolio_validation_auc": val_metrics["auc"],
                "portfolio_test_auc": fixed_test_metrics["auc"],
                "portfolio_test_top_decile_precision": fixed_test_metrics["precision_top_decile"],
                "portfolio_test_top_decile_excess": fixed_test_metrics["mean_return_top_decile"],
                **portfolio,
            }
        )
        candidate_rows.extend(year_candidates)

    if not selected_rows:
        raise SystemExit("No nested GNB comparison rows were produced.")
    return (
        pd.DataFrame(candidate_rows),
        pd.DataFrame(fold_rows),
        pd.DataFrame(selected_rows),
    )


def summarize_fixed(portfolios: pd.DataFrame) -> pd.DataFrame:
    summary = (
        portfolios.groupby("variant", as_index=False)
        .agg(
            years=("test_year", "nunique"),
            mean_test_auc=("test_auc", "mean"),
            mean_test_top_decile_precision=("test_top_decile_precision", "mean"),
            mean_test_top_decile_excess=("test_top_decile_excess", "mean"),
            positive_top_decile_years=("test_top_decile_excess", lambda s: int((s > 0).sum())),
            mean_portfolio_return=("portfolio_total_return", "mean"),
            mean_monthly_spy_return=("spy_monthly_dca_return", "mean"),
            mean_portfolio_excess_monthly=("portfolio_excess_vs_monthly_spy", "mean"),
            median_portfolio_excess_monthly=("portfolio_excess_vs_monthly_spy", "median"),
            mean_portfolio_excess_trade_matched=("portfolio_excess_vs_trade_matched_spy", "mean"),
            positive_portfolio_years=("portfolio_excess_vs_monthly_spy", lambda s: int((s > 0).sum())),
            average_filled_orders=("orders_filled", "mean"),
        )
        .sort_values("variant")
    )
    baseline = summary[summary["variant"].eq("baseline")].iloc[0]
    for column in (
        "mean_test_auc",
        "mean_test_top_decile_precision",
        "mean_test_top_decile_excess",
        "mean_portfolio_return",
        "mean_portfolio_excess_monthly",
        "mean_portfolio_excess_trade_matched",
    ):
        summary[f"delta_{column}_vs_baseline"] = summary[column] - baseline[column]
    return summary


def attach_nested_baseline_portfolio(
    selected: pd.DataFrame,
    fixed_portfolios: pd.DataFrame,
) -> pd.DataFrame:
    baseline = fixed_portfolios[fixed_portfolios["variant"].eq("baseline")][
        [
            "test_year",
            "portfolio_total_return",
            "portfolio_excess_vs_monthly_spy",
            "portfolio_excess_vs_trade_matched_spy",
        ]
    ].rename(
        columns={
            "test_year": "outer_test_year",
            "portfolio_total_return": "baseline_portfolio_return",
            "portfolio_excess_vs_monthly_spy": "baseline_portfolio_excess_monthly",
            "portfolio_excess_vs_trade_matched_spy": "baseline_portfolio_excess_trade_matched",
        }
    )
    if baseline["outer_test_year"].duplicated().any():
        raise ValueError("baseline fixed portfolio has duplicate test years")
    merged = selected.merge(
        baseline,
        on="outer_test_year",
        how="left",
        validate="one_to_one",
    )
    if merged["baseline_portfolio_return"].isna().any():
        missing = merged.loc[
            merged["baseline_portfolio_return"].isna(), "outer_test_year"
        ].tolist()
        raise ValueError(f"missing baseline portfolio rows for outer years: {missing}")
    merged["delta_portfolio_return_vs_baseline"] = (
        merged["portfolio_total_return"] - merged["baseline_portfolio_return"]
    )
    merged["delta_portfolio_excess_monthly_vs_baseline"] = (
        merged["portfolio_excess_vs_monthly_spy"]
        - merged["baseline_portfolio_excess_monthly"]
    )
    merged["delta_portfolio_excess_trade_matched_vs_baseline"] = (
        merged["portfolio_excess_vs_trade_matched_spy"]
        - merged["baseline_portfolio_excess_trade_matched"]
    )
    return merged


def summarize_nested(selected: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "years": int(selected["outer_test_year"].nunique()),
                "mean_baseline_refit_auc": selected["baseline_refit_test_auc"].mean(),
                "mean_nested_refit_auc": selected["nested_refit_test_auc"].mean(),
                "delta_mean_nested_refit_auc_vs_baseline": (
                    selected["nested_refit_test_auc"].mean()
                    - selected["baseline_refit_test_auc"].mean()
                ),
                "mean_baseline_refit_top_decile_precision": selected[
                    "baseline_refit_test_top_decile_precision"
                ].mean(),
                "mean_nested_refit_top_decile_precision": selected[
                    "nested_refit_test_top_decile_precision"
                ].mean(),
                "delta_mean_nested_refit_top_decile_precision_vs_baseline": (
                    selected["nested_refit_test_top_decile_precision"].mean()
                    - selected["baseline_refit_test_top_decile_precision"].mean()
                ),
                "mean_baseline_refit_top_decile_excess": selected[
                    "baseline_refit_test_top_decile_excess"
                ].mean(),
                "mean_nested_refit_top_decile_excess": selected[
                    "nested_refit_test_top_decile_excess"
                ].mean(),
                "delta_mean_nested_refit_top_decile_excess_vs_baseline": (
                    selected["nested_refit_test_top_decile_excess"].mean()
                    - selected["baseline_refit_test_top_decile_excess"].mean()
                ),
                "positive_nested_refit_top_decile_years": int(
                    (selected["nested_refit_test_top_decile_excess"] > 0).sum()
                ),
                "mean_baseline_portfolio_return": selected[
                    "baseline_portfolio_return"
                ].mean(),
                "mean_portfolio_return": selected["portfolio_total_return"].mean(),
                "mean_monthly_spy_return": selected["spy_monthly_dca_return"].mean(),
                "mean_baseline_portfolio_excess_monthly": selected[
                    "baseline_portfolio_excess_monthly"
                ].mean(),
                "mean_portfolio_excess_monthly": selected[
                    "portfolio_excess_vs_monthly_spy"
                ].mean(),
                "delta_mean_portfolio_excess_monthly_vs_baseline": selected[
                    "delta_portfolio_excess_monthly_vs_baseline"
                ].mean(),
                "mean_portfolio_excess_trade_matched": selected[
                    "portfolio_excess_vs_trade_matched_spy"
                ].mean(),
                "positive_portfolio_years": int(
                    (selected["portfolio_excess_vs_monthly_spy"] > 0).sum()
                ),
            }
        ]
    )


def _pct(value: object) -> str:
    return "" if pd.isna(value) else f"{float(value) * 100:.2f}%"


def _num(value: object) -> str:
    return "" if pd.isna(value) else f"{float(value):.4f}"


def write_html(
    fixed_portfolios: pd.DataFrame,
    fixed_summary: pd.DataFrame,
    nested_selected: pd.DataFrame,
    nested_summary: pd.DataFrame,
    path: Path,
    args: argparse.Namespace,
) -> None:
    summary_rows = []
    for row in fixed_summary.itertuples(index=False):
        summary_rows.append(
            "<tr>"
            f"<td><b>{html.escape(row.variant)}</b></td>"
            f"<td class='num'>{_num(row.mean_test_auc)}</td>"
            f"<td class='num'>{_num(row.delta_mean_test_auc_vs_baseline)}</td>"
            f"<td class='num'>{_num(row.mean_test_top_decile_precision)}</td>"
            f"<td class='num'>{_pct(row.mean_test_top_decile_excess)}</td>"
            f"<td class='num'>{_pct(row.delta_mean_test_top_decile_excess_vs_baseline)}</td>"
            f"<td class='num'>{int(row.positive_top_decile_years)}/{int(row.years)}</td>"
            f"<td class='num'>{_pct(row.mean_portfolio_return)}</td>"
            f"<td class='num'>{_pct(row.mean_portfolio_excess_monthly)}</td>"
            f"<td class='num'>{_pct(row.delta_mean_portfolio_excess_monthly_vs_baseline)}</td>"
            f"<td class='num'>{_pct(row.mean_portfolio_excess_trade_matched)}</td>"
            f"<td class='num'>{int(row.positive_portfolio_years)}/{int(row.years)}</td>"
            "</tr>"
        )

    fixed_rows = []
    for row in fixed_portfolios.sort_values(["test_year", "variant"]).itertuples(index=False):
        fixed_rows.append(
            "<tr>"
            f"<td class='num'>{int(row.test_year)}</td>"
            f"<td>{html.escape(row.variant)}</td>"
            f"<td class='num'>{int(row.feature_count)}</td>"
            f"<td class='num'>{_num(row.test_auc)}</td>"
            f"<td class='num'>{_num(row.test_top_decile_precision)}</td>"
            f"<td class='num'>{_pct(row.test_top_decile_excess)}</td>"
            f"<td class='num'>{int(row.selected_signals)}</td>"
            f"<td class='num'>{int(row.orders_filled)}</td>"
            f"<td class='num'>{_pct(row.portfolio_total_return)}</td>"
            f"<td class='num'>{_pct(row.spy_monthly_dca_return)}</td>"
            f"<td class='num'>{_pct(row.portfolio_excess_vs_monthly_spy)}</td>"
            "</tr>"
        )

    nested_rows = []
    for row in nested_selected.sort_values("outer_test_year").itertuples(index=False):
        nested_rows.append(
            "<tr>"
            f"<td class='num'>{int(row.outer_test_year)}</td>"
            f"<td><b>{html.escape(row.selected_variant)}</b></td>"
            f"<td>{html.escape(str(row.inner_validation_years))}</td>"
            f"<td class='num'>{_pct(row.mean_val_top_decile_excess)}</td>"
            f"<td class='num'>{_num(row.baseline_refit_test_auc)}</td>"
            f"<td class='num'>{_num(row.nested_refit_test_auc)}</td>"
            f"<td class='num'>{_pct(row.baseline_refit_test_top_decile_excess)}</td>"
            f"<td class='num'>{_pct(row.nested_refit_test_top_decile_excess)}</td>"
            f"<td class='num'>{_pct(row.baseline_portfolio_return)}</td>"
            f"<td class='num'>{_pct(row.portfolio_total_return)}</td>"
            f"<td class='num'>{_pct(row.baseline_portfolio_excess_monthly)}</td>"
            f"<td class='num'>{_pct(row.portfolio_excess_vs_monthly_spy)}</td>"
            f"<td class='num'>{_pct(row.delta_portfolio_excess_monthly_vs_baseline)}</td>"
            "</tr>"
        )

    nested = nested_summary.iloc[0]
    document = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Gaussian NB Feature Engineering Comparison</title>
<style>
:root{{--bg:#f5f6f8;--paper:#fff;--ink:#17212b;--muted:#617080;--line:#d8dee6;--head:#e9edf2;--green:#176b55;--warn:#8a6516}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--ink);font-family:Aptos,"Segoe UI",Arial,sans-serif;line-height:1.45}}
main{{max-width:1380px;margin:0 auto;padding:34px 24px 56px}}h1{{margin:0 0 8px;font-size:29px}}h2{{font-size:18px;margin:28px 0 9px}}
p{{color:var(--muted);max-width:1080px}}.note{{background:var(--paper);border:1px solid var(--line);border-left:4px solid var(--green);border-radius:8px;padding:12px 14px;margin:14px 0;color:var(--muted)}}
.warn{{border-left-color:var(--warn)}}.table-wrap{{overflow-x:auto;background:var(--paper);border:1px solid var(--line);border-radius:8px}}
table{{width:100%;border-collapse:collapse;font-size:13px}}th,td{{padding:8px 9px;border-bottom:1px solid #edf0f3;text-align:left;white-space:nowrap}}
th{{background:var(--head)}}.num{{text-align:right;font-variant-numeric:tabular-nums}}
</style></head><body><main>
<h1>Gaussian NB: Baseline vs Engineered Features</h1>
<p>Retrospective {args.start_test_year}&ndash;{args.end_test_year} comparison of these predefined Gaussian NB variants:
{html.escape(", ".join(args.variants))}.</p>
<div class="note"><b>Score ensemble:</b> <code>ensemble_baseline_dup_3_2_2</code>
trains baseline GNB and log1p 3/2/2 duplicated GNB independently, then averages
their positive-class probabilities 50/50. The weights are fixed before validation
and test evaluation. Rank ensembles instead convert each component's stable
log-odds to percentiles using only its training-score distribution, then average
the two percentiles 50/50. Test-year score distributions are not used to define
the transformation.</div>
<div class="note"><b>Fixed comparison:</b> train through Y-2, validate on Y-1, test on Y.
The same fitted model supplies validation thresholds and test portfolio scores. Starting
capital {args.capital:,.0f}; q90-q95 trades buy {args.p90_notional:,.0f}, above q95 buy
{args.p95_notional:,.0f}; next-close entry and {args.portfolio_hold_days}-session holding period
(signals/scores/thresholds come from the 20d-label model regardless of the hold).</div>
<div class="note warn"><b>Interpretation:</b> these feature candidates were motivated using
retrospective correlation and importance analyses. The experiment can show whether they are
robust under chronological splits, but these years are not a newly untouched holdout.</div>
<h2>Fixed Walk-Forward And Portfolio Summary</h2>
<div class="table-wrap"><table><thead><tr><th>Variant</th><th class="num">Mean AUC</th>
<th class="num">&Delta; AUC</th><th class="num">Top-decile precision</th>
<th class="num">Top-decile excess</th><th class="num">&Delta; top-decile excess</th>
<th class="num">Positive top-decile</th><th class="num">Portfolio</th>
<th class="num">Excess vs monthly SPY</th><th class="num">&Delta; excess monthly</th>
<th class="num">Excess vs trade-time SPY</th>
<th class="num">Positive portfolio</th></tr></thead><tbody>{''.join(summary_rows)}</tbody></table></div>
<h2>Fixed Yearly Detail</h2>
<div class="table-wrap"><table><thead><tr><th class="num">Year</th><th>Variant</th>
<th class="num">Features</th><th class="num">AUC</th><th class="num">Top-decile precision</th>
<th class="num">Top-decile excess</th><th class="num">Signals</th><th class="num">Filled</th>
<th class="num">Portfolio</th><th class="num">SPY monthly</th>
<th class="num">Excess monthly</th></tr></thead><tbody>{''.join(fixed_rows)}</tbody></table></div>
<h2>Nested Rolling-Origin Variant Selection</h2>
<div class="note">Each outer year selects one variant using only earlier rolling validation
folds. Normal test metrics refit the selected variant on all rows before Y. The companion
portfolio keeps one model trained through Y-2 so its Y-1 score thresholds and Y scores are
directly comparable. Against the baseline under matching protocols, nested-selected mean AUC
changes by <b>{_num(nested.delta_mean_nested_refit_auc_vs_baseline)}</b>, top-decile excess
changes by <b>{_pct(nested.delta_mean_nested_refit_top_decile_excess_vs_baseline)}</b>, and
portfolio excess versus monthly SPY changes by
<b>{_pct(nested.delta_mean_portfolio_excess_monthly_vs_baseline)}</b>.</div>
<div class="table-wrap"><table><thead><tr><th class="num">Outer year</th><th>Selected variant</th>
<th>Inner validation years</th><th class="num">Mean inner excess</th>
<th class="num">Baseline refit AUC</th><th class="num">Selected refit AUC</th>
<th class="num">Baseline refit excess</th><th class="num">Selected refit excess</th>
<th class="num">Baseline portfolio</th><th class="num">Selected portfolio</th>
<th class="num">Baseline portfolio excess</th><th class="num">Selected portfolio excess</th>
<th class="num">&Delta; portfolio excess</th>
</tr></thead><tbody>{''.join(nested_rows)}</tbody></table></div>
</main></body></html>"""
    path.write_text(document, encoding="utf-8")


def main() -> None:
    args = build_parser().parse_args()
    if "baseline" not in args.variants:
        raise SystemExit("--variants must include baseline for baseline deltas")
    if len(set(args.variants)) != len(args.variants):
        raise SystemExit("--variants must not contain duplicates")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    events = load_combined_events(args)
    for column in ("filed_date", "entry_date", "exit_date"):
        events[column] = pd.to_datetime(events[column])

    fixed_metrics, fixed_portfolios = run_fixed_comparison(events, args)
    nested_candidates, nested_folds, nested_selected = run_nested_comparison(events, args)
    nested_selected = attach_nested_baseline_portfolio(
        nested_selected, fixed_portfolios
    )
    fixed_summary = summarize_fixed(fixed_portfolios)
    nested_summary = summarize_nested(nested_selected)

    outputs = {
        "fixed_metrics_csv": output_dir / "ml_gnb_fixed_metrics.csv",
        "fixed_portfolios_csv": output_dir / "ml_gnb_fixed_portfolios.csv",
        "fixed_summary_csv": output_dir / "ml_gnb_fixed_summary.csv",
        "nested_candidates_csv": output_dir / "ml_gnb_nested_candidates.csv",
        "nested_folds_csv": output_dir / "ml_gnb_nested_folds.csv",
        "nested_selected_csv": output_dir / "ml_gnb_nested_selected.csv",
        "nested_summary_csv": output_dir / "ml_gnb_nested_summary.csv",
        "html": output_dir / "ml_gnb_feature_comparison.html",
    }
    fixed_metrics.to_csv(outputs["fixed_metrics_csv"], index=False)
    fixed_portfolios.to_csv(outputs["fixed_portfolios_csv"], index=False)
    fixed_summary.to_csv(outputs["fixed_summary_csv"], index=False)
    nested_candidates.to_csv(outputs["nested_candidates_csv"], index=False)
    nested_folds.to_csv(outputs["nested_folds_csv"], index=False)
    nested_selected.to_csv(outputs["nested_selected_csv"], index=False)
    nested_summary.to_csv(outputs["nested_summary_csv"], index=False)
    write_html(
        fixed_portfolios,
        fixed_summary,
        nested_selected,
        nested_summary,
        outputs["html"],
        args,
    )
    print(
        json.dumps(
            {
                key: str(value) for key, value in outputs.items()
            }
            | {
                "variants": list(args.variants),
                "years": sorted(int(year) for year in fixed_portfolios["test_year"].unique()),
                "nested_selected_by_year": {
                    str(int(row.outer_test_year)): row.selected_variant
                    for row in nested_selected.itertuples(index=False)
                },
                "evaluation": "retrospective chronological comparison; not an untouched holdout",
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
