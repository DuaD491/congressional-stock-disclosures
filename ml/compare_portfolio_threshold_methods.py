"""Compare five score threshold methods for the fixed log1p GNB portfolio.

Canonical inputs:

- historical: ``ml_baseline_events_spycandidate``
- live: ``ml_live_events_spyclean``
- VIX: ``market_vix_daily_cboe``
- active feature variant: ``exact_trade_size_sector_unknown``

For each outer test year Y, this driver compares:

1. ``previous_year``: fit through Y minus 2, derive q90 and q95 from Y minus 1.
2. ``all_training_rows``: fit through Y minus 2, derive q90 and q95 from the
   same fitting rows. This is an in sample calibration sensitivity.
3. ``three_year_oos``: fit through Y minus 4, score Y minus 3 through Y minus 1
   without refitting, calculate each year's q90 and q95, and average the three
   yearly cutoffs. This is out of sample but uses an older fitted model.
4. ``fixed_090_095``: fit through Y minus 2 and use raw score cutoffs 0.90 and
   0.95. Gaussian NB scores are not calibrated probabilities, so this is a
   diagnostic rather than a recommended rule.
5. ``validation_selected``: fit through Y minus 2 and select one percentile
   pair from a fixed grid using only Y minus 1 portfolio excess, then apply the
   selected pair to Y once.

All methods use fixed log1p Gaussian NB, EUR 12,000 starting capital, EUR
500/1,000 tickets, next stock close execution, a twenty session hold, zero
costs, and cash drops for unaffordable orders. Complete years 2020 to 2025 are
summarized and partial 2026 is separate.

This is a retrospective threshold sensitivity over development years. It does
not create untouched holdout evidence, and the threshold grid must not be
expanded after viewing the results.
"""

from __future__ import annotations

import argparse
import html
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.naive_bayes import GaussianNB

from compare_gnb_xgboost_portfolio_sizing import (
    CALENDAR_SLACK_DAYS,
    run_year_portfolios,
    summarize_portfolios,
)
from ml_core.data_canon import (
    CANONICAL_ACTIVE_FEATURE_VARIANT,
    CANONICAL_SAME_CLOSE_TABLES,
    CANONICAL_VIX_TABLE,
    run_stamp,
    write_run_stamp,
)
from ml_core.datasets import apply_training_buckets, load_combined_events
from ml_core.event_frame import add_derived_match_flags
from ml_core.gnb_features import build_gnb_design_matrices
from ml_core.metrics import evaluate
from ml_core.models import score_model
from ml_core.portfolio import (
    build_price_lookup,
    load_prices,
    load_spy_prices,
    spy_monthly_dca_return,
)
from portfolio_cost_capacity_sweep import CAPITAL, HOLD, build_intents
from portfolio_finance_statistics import calculate_statistics


MODEL = "gaussian_nb_log1p"
TARGET_COL = "label_excess_20d"
RETURN_COL = "excess_return_20d"
P90_NOTIONAL = 500.0
P95_NOTIONAL = 1000.0
THRESHOLD_METHODS = (
    "previous_year",
    "all_training_rows",
    "three_year_oos",
    "fixed_090_095",
    "validation_selected",
)
VALIDATION_PERCENTILE_GRID = (
    ("q80_q90", 0.80, 0.90),
    ("q85_q95", 0.85, 0.95),
    ("q90_q95", 0.90, 0.95),
    ("q90_q975", 0.90, 0.975),
    ("q95_q99", 0.95, 0.99),
)
VALIDATION_PORTFOLIO_EMBARGO_DAYS = 45


@dataclass
class ScoreSet:
    """One fitted GNB and its scores on train, calibration, and test rows."""

    train: pd.DataFrame
    calibration: pd.DataFrame
    test: pd.DataFrame
    train_scores: np.ndarray
    calibration_scores: np.ndarray
    test_scores: np.ndarray
    feature_count: int


def protocol_years(test_year: int) -> dict[str, object]:
    """Return the fixed temporal boundaries for one outer test year."""
    return {
        "test_year": int(test_year),
        "base_train_through": int(test_year - 2),
        "previous_validation_year": int(test_year - 1),
        "multiyear_train_through": int(test_year - 4),
        "multiyear_calibration_years": tuple(range(test_year - 3, test_year)),
    }


def _prepare_three_way(
    events: pd.DataFrame,
    train_mask: pd.Series,
    calibration_mask: pd.Series,
    test_mask: pd.Series,
    *,
    top_tickers: int,
    top_names: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train = events[train_mask].copy()
    calibration = events[calibration_mask].copy()
    test = events[test_mask].copy()
    if train.empty or calibration.empty or test.empty:
        raise ValueError("threshold comparison split contains an empty frame")
    train, calibration, test = apply_training_buckets(
        train,
        calibration,
        test,
        top_tickers=top_tickers,
        top_names=top_names,
    )
    return (
        add_derived_match_flags(train),
        add_derived_match_flags(calibration),
        add_derived_match_flags(test),
    )


def fit_log1p_score_set(
    train: pd.DataFrame,
    calibration: pd.DataFrame,
    test: pd.DataFrame,
) -> ScoreSet:
    """Fit one log1p GNB and score all three supplied frames."""
    train_x, calibration_x, test_x, names = build_gnb_design_matrices(
        train,
        calibration,
        test,
        variant="log1p",
    )
    model = GaussianNB()
    model.fit(train_x, train[TARGET_COL].to_numpy(dtype=int))
    return ScoreSet(
        train=train,
        calibration=calibration,
        test=test,
        train_scores=score_model(model, train_x),
        calibration_scores=score_model(model, calibration_x),
        test_scores=score_model(model, test_x),
        feature_count=len(names),
    )


def percentile_thresholds(
    scores: np.ndarray,
    *,
    lower_quantile: float,
    upper_quantile: float,
) -> tuple[float, float]:
    """Calculate ordered finite score quantiles."""
    values = np.asarray(scores, dtype=float)
    if values.size == 0 or not np.isfinite(values).all():
        raise ValueError("threshold scores must be finite and nonempty")
    if not 0.0 < lower_quantile < upper_quantile < 1.0:
        raise ValueError("threshold quantiles must satisfy 0 < lower < upper < 1")
    q90 = float(np.quantile(values, lower_quantile))
    q95 = float(np.quantile(values, upper_quantile))
    if q90 > q95:
        raise AssertionError("lower score threshold exceeds upper threshold")
    return q90, q95


def equal_year_thresholds(
    calibration: pd.DataFrame,
    scores: np.ndarray,
    *,
    expected_years: tuple[int, ...],
) -> tuple[float, float, pd.DataFrame]:
    """Average yearly q90 and q95 values with equal weight per year."""
    values = np.asarray(scores, dtype=float)
    if len(calibration) != len(values):
        raise ValueError("calibration score count does not match rows")
    frame = pd.DataFrame(
        {
            "year": calibration["year"].to_numpy(dtype=int),
            "score": values,
        }
    )
    actual_years = tuple(sorted(frame["year"].unique().tolist()))
    if actual_years != tuple(expected_years):
        raise ValueError(
            f"expected calibration years {expected_years}, got {actual_years}"
        )
    rows = []
    for year, group in frame.groupby("year", sort=True):
        q90, q95 = percentile_thresholds(
            group["score"].to_numpy(dtype=float),
            lower_quantile=0.90,
            upper_quantile=0.95,
        )
        rows.append(
            {
                "calibration_year": int(year),
                "rows": int(len(group)),
                "year_q90": q90,
                "year_q95": q95,
            }
        )
    yearly = pd.DataFrame(rows)
    return (
        float(yearly["year_q90"].mean()),
        float(yearly["year_q95"].mean()),
        yearly,
    )


def selected_rows(
    frame: pd.DataFrame,
    scores: np.ndarray,
    *,
    q90: float,
    q95: float,
    method: str,
    evaluation_year: int,
) -> pd.DataFrame:
    """Apply fixed raw score thresholds and preserve portfolio fields."""
    values = np.asarray(scores, dtype=float)
    if len(frame) != len(values):
        raise ValueError("evaluation score count does not match rows")
    if not np.isfinite(values).all() or not np.isfinite([q90, q95]).all():
        raise ValueError("scores and thresholds must be finite")
    if q90 > q95:
        raise ValueError("q90 threshold cannot exceed q95 threshold")
    keep = values >= q90
    selected = frame.loc[keep].copy()
    selected["score"] = values[keep]
    selected["band"] = np.where(
        selected["score"] >= q95,
        "q95_plus",
        "q90_95",
    )
    selected["test_year"] = int(evaluation_year)
    selected["threshold_method"] = method
    selected["q90"] = float(q90)
    selected["q95"] = float(q95)
    return selected


def embargo_validation_portfolio_rows(
    selected: pd.DataFrame,
    *,
    outer_test_year: int,
    embargo_days: int = VALIDATION_PORTFOLIO_EMBARGO_DAYS,
) -> pd.DataFrame:
    """Exclude validation entries whose hold could reach the test year."""
    if embargo_days < 1:
        raise ValueError("validation portfolio embargo must be positive")
    entry_dates = pd.to_datetime(selected["entry_date"], errors="raise")
    cutoff = pd.Timestamp(year=outer_test_year, month=1, day=1) - pd.Timedelta(
        days=embargo_days
    )
    return selected.loc[entry_dates <= cutoff].copy()


def threshold_metrics(
    test: pd.DataFrame,
    scores: np.ndarray,
    selected: pd.DataFrame,
) -> dict[str, object]:
    """Return ranking metrics plus outcomes among threshold selected rows."""
    ranking = evaluate(
        test,
        np.asarray(scores, dtype=float),
        target_col=TARGET_COL,
        return_col=RETURN_COL,
    )
    selected_returns = pd.to_numeric(
        selected[RETURN_COL], errors="coerce"
    ).dropna()
    selected_labels = pd.to_numeric(
        selected[TARGET_COL], errors="coerce"
    ).dropna()
    return {
        "test_auc": ranking["auc"],
        "test_top_decile_precision": ranking["precision_top_decile"],
        "test_top_decile_excess": ranking["mean_return_top_decile"],
        "selected_signals": int(len(selected)),
        "selected_share": float(len(selected) / len(test)),
        "selected_precision": (
            float(selected_labels.mean()) if not selected_labels.empty else np.nan
        ),
        "selected_mean_excess": (
            float(selected_returns.mean()) if not selected_returns.empty else np.nan
        ),
        "selected_median_excess": (
            float(selected_returns.median())
            if not selected_returns.empty
            else np.nan
        ),
    }


def build_method_intents(
    selected_by_method: dict[str, pd.DataFrame],
    *,
    p90_notional: float,
    p95_notional: float,
) -> pd.DataFrame:
    """Build portfolio intents for each method with fixed ticket amounts."""
    if p90_notional <= 0 or p95_notional < p90_notional:
        raise ValueError("ticket amounts must satisfy 0 < p90 <= p95")
    parts: list[pd.DataFrame] = []
    next_intent_id = 0
    for method, selected in selected_by_method.items():
        if selected.empty:
            continue
        intents = build_intents(selected).reset_index(drop=True)
        intents["notional"] = np.where(
            selected["band"].to_numpy() == "q95_plus",
            float(p95_notional),
            float(p90_notional),
        )
        intents["intent_id"] = np.arange(
            next_intent_id, next_intent_id + len(intents), dtype=int
        )
        next_intent_id += len(intents)
        intents["model"] = MODEL
        intents["sizing"] = method
        intents["setup"] = f"{MODEL}__{method}"
        parts.append(intents)
    if not parts:
        raise ValueError("no selected signals available for portfolio")
    return pd.concat(parts, ignore_index=True)


def choose_validation_candidate(candidates: pd.DataFrame) -> str:
    """Choose by validation portfolio excess, then Sharpe, then grid order."""
    required = {
        "candidate",
        "candidate_order",
        "validation_portfolio_excess",
        "validation_sharpe",
    }
    missing = required.difference(candidates.columns)
    if missing:
        raise ValueError(f"candidate table missing columns: {sorted(missing)}")
    ranked = candidates.copy()
    ranked["_excess"] = pd.to_numeric(
        ranked["validation_portfolio_excess"], errors="coerce"
    ).fillna(-np.inf)
    ranked["_sharpe"] = pd.to_numeric(
        ranked["validation_sharpe"], errors="coerce"
    ).fillna(-np.inf)
    ranked = ranked.sort_values(
        ["_excess", "_sharpe", "candidate_order"],
        ascending=[False, False, True],
        kind="mergesort",
    )
    if ranked.empty or not np.isfinite(ranked.iloc[0]["_excess"]):
        raise ValueError("no finite validation candidate result")
    return str(ranked.iloc[0]["candidate"])


def _portfolio_calendar(
    db_path: str,
    intents: pd.DataFrame,
    *,
    year: int,
    capital: float,
) -> tuple[pd.DatetimeIndex, float]:
    calendar = load_spy_prices(
        db_path,
        intents["entry_date"].min(),
        intents["entry_date"].max()
        + pd.Timedelta(days=CALENDAR_SLACK_DAYS),
    ).index
    spy_year = load_spy_prices(
        db_path,
        pd.Timestamp(year=year, month=1, day=1),
        pd.Timestamp(year=year, month=12, day=31),
    )
    return calendar, spy_monthly_dca_return(spy_year, capital=capital)


def _format_table(frame: pd.DataFrame) -> str:
    display = frame.copy()
    for column in display:
        if any(
            token in column
            for token in (
                "return",
                "excess",
                "drawdown",
                "precision",
                "share",
                "auc",
                "confidence",
                "standard_deviation",
            )
        ):
            display[column] = display[column].map(
                lambda value: "" if pd.isna(value) else f"{value:.2%}"
            )
        elif "profit_eur" in column:
            display[column] = display[column].map(
                lambda value: "" if pd.isna(value) else f"{value:,.2f}"
            )
        elif column in {
            "mean_sharpe",
            "sharpe",
            "t_statistic_unadjusted",
            "p_value_two_sided_unadjusted",
            "q90",
            "q95",
        }:
            display[column] = display[column].map(
                lambda value: "" if pd.isna(value) else f"{value:.4f}"
            )
    return display.to_html(index=False, border=0, escape=True)


def render_html(
    threshold_yearly: pd.DataFrame,
    threshold_summary: pd.DataFrame,
    portfolio_yearly: pd.DataFrame,
    portfolio_summary: pd.DataFrame,
    finance_statistics: pd.DataFrame,
    tuning_candidates: pd.DataFrame,
    multiyear_details: pd.DataFrame,
) -> str:
    """Render a plain language comparison page."""
    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>Portfolio score threshold comparison</title>
<style>
body{{font-family:Arial,sans-serif;background:#f4f6f8;color:#10233f;margin:0}}
main{{max-width:1600px;margin:auto;padding:30px}} section{{background:#fff;
border:1px solid #d7e0e8;padding:20px;margin:18px 0}} p,li{{line-height:1.5}}
.note{{border-left:5px solid #13795b;background:#eaf6f1;padding:13px 17px}}
.warn{{border-left-color:#b66b00;background:#fff4df}} table{{width:100%;
border-collapse:collapse;font-size:12px}} th{{background:#e8edf3}} th,td{{
padding:7px;border-bottom:1px solid #d8e0e8;text-align:right}}
th:first-child,td:first-child,th:nth-child(2),td:nth-child(2){{text-align:left}}
@media(max-width:900px){{main{{padding:14px;overflow-x:auto}}}}
</style></head><body><main>
<h1>How should the portfolio score threshold be set?</h1>
<p>Generated {html.escape(generated)}. Fixed log1p Gaussian Naive Bayes,
EUR 12,000 capital, EUR 500/1,000 tickets, and complete years 2020 to 2025.
Partial 2026 is reported separately.</p>
<div class="note"><b>The threshold is a score cutoff.</b> Scores below the
lower cutoff are not traded. Scores between the two cutoffs receive EUR 500.
Scores above the upper cutoff receive EUR 1,000.</div>
<section><h2>Portfolio summary</h2>
{_format_table(portfolio_summary)}</section>
<section><h2>Annual finance statistics</h2>
{_format_table(finance_statistics)}</section>
<section><h2>Selected trade outcomes</h2>
{_format_table(threshold_summary)}</section>
<section><h2>Portfolio result by year</h2>
{_format_table(portfolio_yearly)}</section>
<section><h2>Thresholds and ranking by year</h2>
{_format_table(threshold_yearly)}</section>
<section><h2>Validation selected candidate grid</h2>
{_format_table(tuning_candidates)}</section>
<section><h2>Three year calibration details</h2>
{_format_table(multiyear_details)}</section>
<div class="note warn"><b>Read with care.</b> The all training row method uses
in sample scores. The fixed score method treats uncalibrated Gaussian Naive
Bayes outputs as if their numerical scale were stable. The three year method
uses an older model because all three calibration years must remain unseen.
The validation selected method adds another tuning choice. All years are
retrospective development evidence, and the candidate grid was fixed before
the run.</div>
</main></body></html>"""


def _summarize_thresholds(
    yearly: pd.DataFrame, *, complete_through_year: int
) -> pd.DataFrame:
    complete = yearly[yearly["test_year"] <= complete_through_year]
    return (
        complete.groupby("threshold_method", as_index=False)
        .agg(
            years=("test_year", "nunique"),
            mean_auc=("test_auc", "mean"),
            mean_top_decile_precision=("test_top_decile_precision", "mean"),
            mean_top_decile_excess=("test_top_decile_excess", "mean"),
            mean_selected_share=("selected_share", "mean"),
            mean_selected_precision=("selected_precision", "mean"),
            mean_selected_excess=("selected_mean_excess", "mean"),
            median_selected_excess=("selected_median_excess", "median"),
            total_selected_signals=("selected_signals", "sum"),
            positive_selected_excess_years=(
                "selected_mean_excess",
                lambda values: int((values > 0).sum()),
            ),
        )
        .sort_values("threshold_method")
        .reset_index(drop=True)
    )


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
    parser.add_argument("--capital", type=float, default=CAPITAL)
    parser.add_argument("--p90-notional", type=float, default=P90_NOTIONAL)
    parser.add_argument("--p95-notional", type=float, default=P95_NOTIONAL)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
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
    events["entry_date"] = pd.to_datetime(events["entry_date"], errors="raise")

    plans: list[dict[str, object]] = []
    price_rows: list[pd.DataFrame] = []
    multiyear_rows: list[dict[str, object]] = []
    years = events["year"]
    for test_year in range(args.start_test_year, args.end_test_year + 1):
        print(f"[scores] test year {test_year}", flush=True)
        boundaries = protocol_years(test_year)
        train, validation, test = _prepare_three_way(
            events,
            years <= boundaries["base_train_through"],
            years == boundaries["previous_validation_year"],
            years == test_year,
            top_tickers=args.top_tickers,
            top_names=args.top_names,
        )
        base = fit_log1p_score_set(train, validation, test)
        current_q90, current_q95 = percentile_thresholds(
            base.calibration_scores,
            lower_quantile=0.90,
            upper_quantile=0.95,
        )
        training_q90, training_q95 = percentile_thresholds(
            base.train_scores,
            lower_quantile=0.90,
            upper_quantile=0.95,
        )

        multi_train, multi_calibration, multi_test = _prepare_three_way(
            events,
            years <= boundaries["multiyear_train_through"],
            years.isin(boundaries["multiyear_calibration_years"]),
            years == test_year,
            top_tickers=args.top_tickers,
            top_names=args.top_names,
        )
        multi = fit_log1p_score_set(
            multi_train, multi_calibration, multi_test
        )
        multi_q90, multi_q95, multi_details = equal_year_thresholds(
            multi.calibration,
            multi.calibration_scores,
            expected_years=boundaries["multiyear_calibration_years"],
        )
        for row in multi_details.to_dict("records"):
            multiyear_rows.append(
                {
                    "outer_test_year": int(test_year),
                    "model_train_through": int(test_year - 4),
                    **row,
                }
            )

        selected = {
            "previous_year": selected_rows(
                base.test,
                base.test_scores,
                q90=current_q90,
                q95=current_q95,
                method="previous_year",
                evaluation_year=test_year,
            ),
            "all_training_rows": selected_rows(
                base.test,
                base.test_scores,
                q90=training_q90,
                q95=training_q95,
                method="all_training_rows",
                evaluation_year=test_year,
            ),
            "three_year_oos": selected_rows(
                multi.test,
                multi.test_scores,
                q90=multi_q90,
                q95=multi_q95,
                method="three_year_oos",
                evaluation_year=test_year,
            ),
            "fixed_090_095": selected_rows(
                base.test,
                base.test_scores,
                q90=0.90,
                q95=0.95,
                method="fixed_090_095",
                evaluation_year=test_year,
            ),
        }

        tuning = []
        for order, (label, lower, upper) in enumerate(
            VALIDATION_PERCENTILE_GRID
        ):
            q90, q95 = percentile_thresholds(
                base.calibration_scores,
                lower_quantile=lower,
                upper_quantile=upper,
            )
            validation_selected = selected_rows(
                base.calibration,
                base.calibration_scores,
                q90=q90,
                q95=q95,
                method=label,
                evaluation_year=test_year - 1,
            )
            validation_selected = embargo_validation_portfolio_rows(
                validation_selected,
                outer_test_year=test_year,
            )
            test_selected = selected_rows(
                base.test,
                base.test_scores,
                q90=q90,
                q95=q95,
                method=label,
                evaluation_year=test_year,
            )
            tuning.append(
                {
                    "candidate": label,
                    "candidate_order": order,
                    "lower_percentile": lower,
                    "upper_percentile": upper,
                    "q90": q90,
                    "q95": q95,
                    "validation_selected": validation_selected,
                    "test_selected": test_selected,
                }
            )
            price_rows.extend([validation_selected, test_selected])
        price_rows.extend(selected.values())
        plans.append(
            {
                "test_year": test_year,
                "base": base,
                "multi": multi,
                "thresholds": {
                    "previous_year": (current_q90, current_q95),
                    "all_training_rows": (training_q90, training_q95),
                    "three_year_oos": (multi_q90, multi_q95),
                    "fixed_090_095": (0.90, 0.95),
                },
                "selected": selected,
                "tuning": tuning,
            }
        )

    relevant = pd.concat(price_rows, ignore_index=True)
    start_date = relevant["entry_date"].min()
    end_date = relevant["entry_date"].max() + pd.Timedelta(
        days=CALENDAR_SLACK_DAYS
    )
    historical_tickers = sorted(
        relevant[relevant["row_source"].ne("live_pipeline")][
            "ticker_normalized"
        ]
        .dropna()
        .unique()
        .tolist()
    )
    live_security_ids = (
        relevant[relevant["row_source"].eq("live_pipeline")]["security_id"]
        .dropna()
        .astype(int)
        .unique()
        .tolist()
        if "security_id" in relevant.columns
        else []
    )
    prices = load_prices(
        args.db_path,
        historical_tickers=historical_tickers,
        live_security_ids=live_security_ids,
        start_date=start_date,
        end_date=end_date,
    )
    price_lookup = build_price_lookup(prices)

    threshold_rows: list[dict[str, object]] = []
    tuning_rows: list[dict[str, object]] = []
    portfolio_parts: list[pd.DataFrame] = []
    for plan in plans:
        test_year = int(plan["test_year"])
        base: ScoreSet = plan["base"]
        multi: ScoreSet = plan["multi"]
        tuning_results = []
        for candidate in plan["tuning"]:
            validation_selected = candidate["validation_selected"]
            validation_intents = build_method_intents(
                {candidate["candidate"]: validation_selected},
                p90_notional=args.p90_notional,
                p95_notional=args.p95_notional,
            )
            calendar, spy_return = _portfolio_calendar(
                args.db_path,
                validation_intents,
                year=test_year - 1,
                capital=args.capital,
            )
            result = run_year_portfolios(
                validation_intents,
                price_lookup,
                calendar,
                test_year=test_year - 1,
                capital=args.capital,
                spy_return=spy_return,
            ).iloc[0]
            tuning_results.append(
                {
                    "outer_test_year": test_year,
                    "validation_year": test_year - 1,
                    "candidate": candidate["candidate"],
                    "candidate_order": candidate["candidate_order"],
                    "lower_percentile": candidate["lower_percentile"],
                    "upper_percentile": candidate["upper_percentile"],
                    "q90": candidate["q90"],
                    "q95": candidate["q95"],
                    "validation_signals": int(len(validation_selected)),
                    "validation_portfolio_return": result["portfolio_return"],
                    "validation_portfolio_excess": result[
                        "excess_vs_monthly_spy"
                    ],
                    "validation_sharpe": result["sharpe"],
                    "validation_max_drawdown": result["max_drawdown"],
                    "selected": False,
                }
            )
        tuning_frame = pd.DataFrame(tuning_results)
        chosen = choose_validation_candidate(tuning_frame)
        tuning_frame.loc[tuning_frame["candidate"].eq(chosen), "selected"] = True
        tuning_rows.extend(tuning_frame.to_dict("records"))
        chosen_spec = next(
            item for item in plan["tuning"] if item["candidate"] == chosen
        )
        selected_by_method = dict(plan["selected"])
        chosen_test = chosen_spec["test_selected"].copy()
        chosen_test["threshold_method"] = "validation_selected"
        selected_by_method["validation_selected"] = chosen_test

        for method, selected in selected_by_method.items():
            scores = (
                multi.test_scores
                if method == "three_year_oos"
                else base.test_scores
            )
            test = multi.test if method == "three_year_oos" else base.test
            if method == "validation_selected":
                q90 = float(chosen_spec["q90"])
                q95 = float(chosen_spec["q95"])
                calibration_source = f"{test_year - 1}:{chosen}"
                train_through = test_year - 2
            else:
                q90, q95 = plan["thresholds"][method]
                calibration_source = {
                    "previous_year": str(test_year - 1),
                    "all_training_rows": f"through {test_year - 2} in sample",
                    "three_year_oos": (
                        f"{test_year - 3} to {test_year - 1}"
                    ),
                    "fixed_090_095": "fixed raw scores",
                }[method]
                train_through = (
                    test_year - 4
                    if method == "three_year_oos"
                    else test_year - 2
                )
            threshold_rows.append(
                {
                    "test_year": test_year,
                    "threshold_method": method,
                    "model_train_through": train_through,
                    "calibration_source": calibration_source,
                    "q90": q90,
                    "q95": q95,
                    **threshold_metrics(test, scores, selected),
                }
            )

        test_intents = build_method_intents(
            selected_by_method,
            p90_notional=args.p90_notional,
            p95_notional=args.p95_notional,
        )
        calendar, spy_return = _portfolio_calendar(
            args.db_path,
            test_intents,
            year=test_year,
            capital=args.capital,
        )
        portfolio_parts.append(
            run_year_portfolios(
                test_intents,
                price_lookup,
                calendar,
                test_year=test_year,
                capital=args.capital,
                spy_return=spy_return,
            )
        )
        print(f"[portfolio] completed {test_year}", flush=True)

    threshold_yearly = pd.DataFrame(threshold_rows)
    threshold_summary = _summarize_thresholds(
        threshold_yearly,
        complete_through_year=args.complete_through_year,
    )
    tuning_candidates = pd.DataFrame(tuning_rows)
    multiyear_details = pd.DataFrame(multiyear_rows)
    portfolio_yearly = pd.concat(portfolio_parts, ignore_index=True).rename(
        columns={"sizing": "threshold_method"}
    )
    portfolio_summary = summarize_portfolios(
        portfolio_yearly.rename(
            columns={"threshold_method": "sizing"}
        ),
        complete_through_year=args.complete_through_year,
    ).rename(columns={"sizing": "threshold_method"})
    finance_statistics = calculate_statistics(
        portfolio_yearly.rename(
            columns={"threshold_method": "sizing"}
        ),
        model=MODEL,
        complete_through_year=args.complete_through_year,
    ).rename(columns={"sizing": "threshold_method"})

    threshold_yearly.to_csv(
        args.output_dir / "threshold_yearly.csv", index=False
    )
    threshold_summary.to_csv(
        args.output_dir / "threshold_summary.csv", index=False
    )
    portfolio_yearly.to_csv(
        args.output_dir / "portfolio_yearly.csv", index=False
    )
    portfolio_summary.to_csv(
        args.output_dir / "portfolio_summary.csv", index=False
    )
    finance_statistics.to_csv(
        args.output_dir / "finance_statistics.csv", index=False
    )
    tuning_candidates.to_csv(
        args.output_dir / "validation_tuning_candidates.csv", index=False
    )
    multiyear_details.to_csv(
        args.output_dir / "three_year_threshold_details.csv", index=False
    )
    (args.output_dir / "threshold_method_comparison.html").write_text(
        render_html(
            threshold_yearly,
            threshold_summary,
            portfolio_yearly,
            portfolio_summary,
            finance_statistics,
            tuning_candidates,
            multiyear_details,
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
                "analysis": "fixed GNB portfolio threshold method comparison",
                "active_feature_variant": args.active_feature_variant,
                "model": MODEL,
                "threshold_methods": list(THRESHOLD_METHODS),
                "validation_percentile_grid": [
                    {
                        "label": label,
                        "lower": lower,
                        "upper": upper,
                    }
                    for label, lower, upper in VALIDATION_PERCENTILE_GRID
                ],
                "validation_portfolio_embargo_days": (
                    VALIDATION_PORTFOLIO_EMBARGO_DAYS
                ),
                "capital": args.capital,
                "p90_notional": args.p90_notional,
                "p95_notional": args.p95_notional,
                "hold_sessions": HOLD,
                "costs": 0.0,
                "complete_through_year": args.complete_through_year,
                "warning": "retrospective development year sensitivity",
            },
        ),
    )
    print(
        json.dumps(
            {
                "output_dir": str(args.output_dir),
                "threshold_summary": threshold_summary.to_dict("records"),
                "portfolio_summary": portfolio_summary.to_dict("records"),
                "finance_statistics": finance_statistics.to_dict("records"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
