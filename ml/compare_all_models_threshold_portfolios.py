"""Compare two score threshold rules across every fixed model.

Canonical inputs:

- historical: ``ml_baseline_events_spycandidate``
- live: ``ml_live_events_spyclean``
- VIX: ``market_vix_daily_cboe``
- active feature variant: ``exact_trade_size_sector_unknown``

For each test year Y and each fixed model:

1. fit through Y minus 2;
2. score the fitting rows, Y minus 1, and Y with that unchanged model;
3. compare q90 and q95 from Y minus 1 with q90 and q95 from the fitting rows;
4. apply each frozen threshold pair to Y once;
5. simulate EUR 12,000 capital with EUR 500/1,000 tickets, next stock close
   execution, a twenty session hold, zero costs, and cash drops.

The model plus matrix stays fixed within each pair. Log1p Gaussian Naive Bayes
uses its model specific matrix. Other models use the generic separate momentum
matrix. The fitting row threshold is in sample calibration and may favor model
families differently. This is a retrospective reference comparison, not an
untouched holdout or a reason to expand the candidate set after execution.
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
from scipy import stats
from sklearn.base import clone

from compare_all_models_nested_walkforward import (
    LOG1P_SETUP,
    active_model_names,
)
from compare_gnb_xgboost_portfolio_sizing import (
    CALENDAR_SLACK_DAYS,
    run_year_portfolios,
    summarize_portfolios,
)
from compare_portfolio_threshold_methods import (
    P90_NOTIONAL,
    P95_NOTIONAL,
    _prepare_three_way,
    percentile_thresholds,
    selected_rows,
    threshold_metrics,
)
from ml_core.data_canon import (
    CANONICAL_ACTIVE_FEATURE_VARIANT,
    CANONICAL_SAME_CLOSE_TABLES,
    CANONICAL_VIX_TABLE,
    run_stamp,
    write_run_stamp,
)
from ml_core.design import build_design_matrices
from ml_core.gnb_features import build_gnb_design_matrices
from ml_core.models import model_specs, score_model
from ml_core.datasets import load_combined_events
from ml_core.portfolio import (
    build_price_lookup,
    load_prices,
    load_spy_prices,
    spy_monthly_dca_return,
)
from portfolio_cost_capacity_sweep import CAPITAL, HOLD, build_intents
from portfolio_finance_statistics import calculate_statistics


TARGET_COL = "label_excess_20d"
THRESHOLD_METHODS = ("previous_year", "all_training_rows")


def fit_all_model_scores(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
) -> dict[str, dict[str, object]]:
    """Fit each model once and return train, validation, and test scores."""
    generic_train, generic_val, generic_test, generic_names = (
        build_design_matrices(
            train,
            validation,
            test,
            feature_mode="separate_momentum",
        )
    )
    generic_train = generic_train[:, 1:]
    generic_val = generic_val[:, 1:]
    generic_test = generic_test[:, 1:]
    log_train, log_val, log_test, log_names = build_gnb_design_matrices(
        train,
        validation,
        test,
        variant="log1p",
    )
    models = dict(model_specs())
    results: dict[str, dict[str, object]] = {}
    for setup in active_model_names():
        if setup == LOG1P_SETUP:
            model = clone(models["gaussian_nb"])
            train_x, val_x, test_x = log_train, log_val, log_test
            feature_count = len(log_names)
            matrix = "gnb_log1p"
        else:
            model = clone(models[setup])
            train_x, val_x, test_x = (
                generic_train,
                generic_val,
                generic_test,
            )
            feature_count = len(generic_names) - 1
            matrix = "generic_separate_momentum"
        model.fit(train_x, train[TARGET_COL].to_numpy(dtype=int))
        results[setup] = {
            "matrix": matrix,
            "feature_count": int(feature_count),
            "train_scores": score_model(model, train_x),
            "validation_scores": score_model(model, val_x),
            "test_scores": score_model(model, test_x),
        }
    return results


def build_all_model_intents(
    selected: dict[tuple[str, str], pd.DataFrame],
    *,
    p90_notional: float,
    p95_notional: float,
) -> pd.DataFrame:
    """Build fixed ticket intents for each model and threshold rule."""
    if p90_notional <= 0 or p95_notional < p90_notional:
        raise ValueError("ticket amounts must satisfy 0 < p90 <= p95")
    parts: list[pd.DataFrame] = []
    intent_id = 0
    for (setup, threshold_method), frame in selected.items():
        if frame.empty:
            continue
        arm = build_intents(frame).reset_index(drop=True)
        arm["notional"] = np.where(
            frame["band"].to_numpy() == "q95_plus",
            float(p95_notional),
            float(p90_notional),
        )
        arm["intent_id"] = np.arange(
            intent_id, intent_id + len(arm), dtype=int
        )
        intent_id += len(arm)
        arm["model"] = setup
        arm["sizing"] = threshold_method
        arm["setup"] = f"{setup}__{threshold_method}"
        parts.append(arm)
    if not parts:
        raise ValueError("no selected model signals available")
    return pd.concat(parts, ignore_index=True)


def add_zero_signal_portfolio_rows(
    simulated: pd.DataFrame,
    selected: dict[tuple[str, str], pd.DataFrame],
    *,
    test_year: int,
    spy_return: float,
) -> pd.DataFrame:
    """Represent valid zero signal arms instead of silently omitting them."""
    actual = (
        set(
            simulated[["model", "sizing"]]
            .itertuples(index=False, name=None)
        )
        if not simulated.empty
        else set()
    )
    rows: list[dict[str, object]] = []
    for key, frame in selected.items():
        if key in actual:
            continue
        if not frame.empty:
            raise AssertionError(
                f"nonempty selected arm was not simulated: {key}"
            )
        model, threshold_method = key
        rows.append(
            {
                "test_year": int(test_year),
                "model": model,
                "sizing": threshold_method,
                "signals": 0,
                "fills": 0,
                "cash_drops": 0,
                "captured_signal_share": float("nan"),
                "profit_eur": 0.0,
                "portfolio_return": 0.0,
                "spy_monthly_dca_return": float(spy_return),
                "excess_vs_monthly_spy": -float(spy_return),
                "sharpe": float("nan"),
                "max_drawdown": 0.0,
                "avg_open_positions": 0.0,
            }
        )
    if rows:
        simulated = pd.concat(
            [simulated, pd.DataFrame(rows)],
            ignore_index=True,
            sort=False,
        )
    expected = set(selected)
    observed = set(
        simulated[["model", "sizing"]].itertuples(index=False, name=None)
    )
    if observed != expected:
        raise AssertionError(
            "portfolio arms do not match selected model and threshold pairs"
        )
    return simulated.sort_values(["model", "sizing"]).reset_index(drop=True)


def paired_threshold_differences(
    portfolio_yearly: pd.DataFrame,
    *,
    complete_through_year: int,
) -> pd.DataFrame:
    """Compare annual all-training excess with previous-year excess."""
    complete = portfolio_yearly[
        portfolio_yearly["test_year"] <= complete_through_year
    ]
    rows: list[dict[str, object]] = []
    for setup, group in complete.groupby("model", sort=False):
        pivot = group.pivot(
            index="test_year",
            columns="threshold_method",
            values="excess_vs_monthly_spy",
        )
        missing = set(THRESHOLD_METHODS).difference(pivot.columns)
        if missing:
            raise ValueError(
                f"{setup} missing threshold methods: {sorted(missing)}"
            )
        differences = (
            pivot["all_training_rows"] - pivot["previous_year"]
        ).dropna()
        if len(differences) < 2:
            raise ValueError(f"{setup} has fewer than two paired years")
        mean = float(differences.mean())
        standard_deviation = float(differences.std(ddof=1))
        standard_error = standard_deviation / np.sqrt(len(differences))
        t_statistic = mean / standard_error
        confidence_low, confidence_high = stats.t.interval(
            0.95,
            df=len(differences) - 1,
            loc=mean,
            scale=standard_error,
        )
        rows.append(
            {
                "model": setup,
                "first_year": int(differences.index.min()),
                "last_year": int(differences.index.max()),
                "paired_years": int(len(differences)),
                "mean_difference": mean,
                "median_difference": float(differences.median()),
                "annual_difference_standard_deviation": standard_deviation,
                "all_training_wins": int((differences > 0).sum()),
                "ties": int(np.isclose(differences, 0.0).sum()),
                "previous_year_wins": int((differences < 0).sum()),
                "t_statistic_unadjusted": float(t_statistic),
                "p_value_two_sided_unadjusted": float(
                    2.0
                    * stats.t.sf(abs(t_statistic), df=len(differences) - 1)
                ),
                "confidence_95_low_unadjusted": float(confidence_low),
                "confidence_95_high_unadjusted": float(confidence_high),
            }
        )
    return pd.DataFrame(rows).sort_values(
        "mean_difference", ascending=False
    ).reset_index(drop=True)


def summarize_threshold_metrics(
    yearly: pd.DataFrame, *, complete_through_year: int
) -> pd.DataFrame:
    complete = yearly[yearly["test_year"] <= complete_through_year]
    return (
        complete.groupby(["model", "threshold_method"], as_index=False)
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
        .sort_values(["model", "threshold_method"])
        .reset_index(drop=True)
    )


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
                "mean_difference",
                "median_difference",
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
    threshold_summary: pd.DataFrame,
    portfolio_summary: pd.DataFrame,
    finance_statistics: pd.DataFrame,
    paired: pd.DataFrame,
    threshold_yearly: pd.DataFrame,
    portfolio_yearly: pd.DataFrame,
) -> str:
    """Render the complete all-model threshold reference."""
    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    mlp_portfolio = portfolio_summary[
        portfolio_summary["model"].eq("shallow_mlp")
    ].set_index("threshold_method")
    mlp_paired = paired[paired["model"].eq("shallow_mlp")].iloc[0]
    mlp_training = mlp_portfolio.loc["all_training_rows"]
    mlp_previous = mlp_portfolio.loc["previous_year"]
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>All model threshold portfolio reference</title>
<style>
body{{font-family:Arial,sans-serif;background:#f4f6f8;color:#10233f;margin:0}}
main{{max-width:1700px;margin:auto;padding:30px}} section{{background:#fff;
border:1px solid #d7e0e8;padding:20px;margin:18px 0}} p,li{{line-height:1.5}}
.note{{border-left:5px solid #13795b;background:#eaf6f1;padding:13px 17px}}
.warn{{border-left-color:#b66b00;background:#fff4df}} table{{width:100%;
border-collapse:collapse;font-size:11px}} th{{background:#e8edf3}} th,td{{
padding:6px;border-bottom:1px solid #d8e0e8;text-align:right}}
th:first-child,td:first-child,th:nth-child(2),td:nth-child(2){{text-align:left}}
@media(max-width:900px){{main{{padding:14px;overflow-x:auto}}}}
</style></head><body><main>
<h1>Do fitting row thresholds help every model?</h1>
<p>Generated {html.escape(generated)}. Every model trains through Y minus 2.
Each model is tested with previous year score percentiles and percentiles from
its own fitting rows. Complete years 2020 to 2025 are summarized. Partial 2026
is separate.</p>
<div class="note"><b>This is a model specific calibration test.</b> Tree and
neural models can fit their training rows more closely than new rows. Their
fitting score percentiles may therefore behave differently from Gaussian
Naive Bayes fitting percentiles.</div>
<section><h2>Main finding</h2>
<p>The fitting row rule helped the fixed seed shallow MLP more than any other
model. Mean portfolio excess rose from
<b>{mlp_previous["mean_excess"]:.2%}</b> to
<b>{mlp_training["mean_excess"]:.2%}</b>. Mean Sharpe rose from
<b>{mlp_previous["mean_sharpe"]:.3f}</b> to
<b>{mlp_training["mean_sharpe"]:.3f}</b>. The fitting row rule won in
<b>{int(mlp_paired["all_training_wins"])}</b> of
<b>{int(mlp_paired["paired_years"])}</b> complete years.</p>
<p>The annual evidence is still uncertain. The mean paired difference was
<b>{mlp_paired["mean_difference"]:.2%}</b>, with an unadjusted 95 percent
interval from <b>{mlp_paired["confidence_95_low_unadjusted"]:.2%}</b> to
<b>{mlp_paired["confidence_95_high_unadjusted"]:.2%}</b>. Signal capture fell
from <b>{mlp_previous["captured_signal_share"]:.2%}</b> to
<b>{mlp_training["captured_signal_share"]:.2%}</b>. This MLP uses the fixed
seed 42, which earlier seed tests found unstable. The result supports a seed
robust MLP follow up, not an immediate default change.</p></section>
<section><h2>Paired annual threshold difference</h2>
<p>Differences are fitting row minus previous year portfolio excess for the
same model and year.</p>{_format_table(paired)}</section>
<section><h2>Portfolio summary</h2>
{_format_table(portfolio_summary)}</section>
<section><h2>Annual finance statistics</h2>
{_format_table(finance_statistics)}</section>
<section><h2>Selected trade outcomes</h2>
{_format_table(threshold_summary)}</section>
<section><h2>Threshold result by year</h2>
{_format_table(threshold_yearly)}</section>
<section><h2>Portfolio result by year</h2>
{_format_table(portfolio_yearly)}</section>
<div class="note warn"><b>Limits:</b> fitting row percentiles are in sample
calibration. The paired t values are unadjusted and use only six annual
differences. These models and years were examined repeatedly. This report is a
retrospective reference and does not select a new default.</div>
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

    years = events["year"]
    plans: list[dict[str, object]] = []
    price_rows: list[pd.DataFrame] = []
    threshold_rows: list[dict[str, object]] = []
    for test_year in range(args.start_test_year, args.end_test_year + 1):
        print(f"[models] test year {test_year}", flush=True)
        train, validation, test = _prepare_three_way(
            events,
            years <= test_year - 2,
            years == test_year - 1,
            years == test_year,
            top_tickers=args.top_tickers,
            top_names=args.top_names,
        )
        scores = fit_all_model_scores(train, validation, test)
        selected: dict[tuple[str, str], pd.DataFrame] = {}
        for setup, values in scores.items():
            previous_q90, previous_q95 = percentile_thresholds(
                values["validation_scores"],
                lower_quantile=0.90,
                upper_quantile=0.95,
            )
            training_q90, training_q95 = percentile_thresholds(
                values["train_scores"],
                lower_quantile=0.90,
                upper_quantile=0.95,
            )
            for method, q90, q95 in (
                (
                    "previous_year",
                    previous_q90,
                    previous_q95,
                ),
                (
                    "all_training_rows",
                    training_q90,
                    training_q95,
                ),
            ):
                frame = selected_rows(
                    test,
                    values["test_scores"],
                    q90=q90,
                    q95=q95,
                    method=method,
                    evaluation_year=test_year,
                )
                selected[(setup, method)] = frame
                price_rows.append(frame)
                threshold_rows.append(
                    {
                        "test_year": int(test_year),
                        "model": setup,
                        "matrix": values["matrix"],
                        "feature_count": values["feature_count"],
                        "model_train_through": int(test_year - 2),
                        "validation_year": int(test_year - 1),
                        "threshold_method": method,
                        "q90": q90,
                        "q95": q95,
                        **threshold_metrics(
                            test,
                            values["test_scores"],
                            frame,
                        ),
                    }
                )
        plans.append(
            {
                "test_year": int(test_year),
                "selected": selected,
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

    portfolio_parts: list[pd.DataFrame] = []
    for plan in plans:
        test_year = int(plan["test_year"])
        spy_year = load_spy_prices(
            args.db_path,
            pd.Timestamp(year=test_year, month=1, day=1),
            pd.Timestamp(year=test_year, month=12, day=31),
        )
        spy_return = spy_monthly_dca_return(spy_year, capital=args.capital)
        nonempty_selected = {
            key: frame
            for key, frame in plan["selected"].items()
            if not frame.empty
        }
        if nonempty_selected:
            intents = build_all_model_intents(
                nonempty_selected,
                p90_notional=args.p90_notional,
                p95_notional=args.p95_notional,
            )
            calendar = load_spy_prices(
                args.db_path,
                intents["entry_date"].min(),
                intents["entry_date"].max()
                + pd.Timedelta(days=CALENDAR_SLACK_DAYS),
            ).index
            simulated = run_year_portfolios(
                intents,
                price_lookup,
                calendar,
                test_year=test_year,
                capital=args.capital,
                spy_return=spy_return,
            )
        else:
            simulated = pd.DataFrame()
        portfolio_parts.append(
            add_zero_signal_portfolio_rows(
                simulated,
                plan["selected"],
                test_year=test_year,
                spy_return=spy_return,
            )
        )
        print(f"[portfolio] completed {test_year}", flush=True)

    threshold_yearly = pd.DataFrame(threshold_rows)
    threshold_summary = summarize_threshold_metrics(
        threshold_yearly,
        complete_through_year=args.complete_through_year,
    )
    portfolio_yearly = pd.concat(portfolio_parts, ignore_index=True).rename(
        columns={"sizing": "threshold_method"}
    )
    portfolio_summary = summarize_portfolios(
        portfolio_yearly.rename(
            columns={"threshold_method": "sizing"}
        ),
        complete_through_year=args.complete_through_year,
    ).rename(columns={"sizing": "threshold_method"})
    finance_parts = []
    for setup in active_model_names():
        finance_parts.append(
            calculate_statistics(
                portfolio_yearly.rename(
                    columns={"threshold_method": "sizing"}
                ),
                model=setup,
                complete_through_year=args.complete_through_year,
            )
        )
    finance_statistics = pd.concat(finance_parts, ignore_index=True).rename(
        columns={"sizing": "threshold_method"}
    )
    paired = paired_threshold_differences(
        portfolio_yearly,
        complete_through_year=args.complete_through_year,
    )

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
    paired.to_csv(
        args.output_dir / "paired_threshold_differences.csv", index=False
    )
    (args.output_dir / "all_models_threshold_portfolios.html").write_text(
        render_html(
            threshold_summary,
            portfolio_summary,
            finance_statistics,
            paired,
            threshold_yearly,
            portfolio_yearly,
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
                "analysis": "all model threshold portfolio reference",
                "active_feature_variant": args.active_feature_variant,
                "models": active_model_names(),
                "threshold_methods": list(THRESHOLD_METHODS),
                "fit_rule": "train through Y-2; test Y once",
                "capital": args.capital,
                "p90_notional": args.p90_notional,
                "p95_notional": args.p95_notional,
                "hold_sessions": HOLD,
                "costs": 0.0,
                "complete_through_year": args.complete_through_year,
                "warning": "retrospective development year reference",
            },
        ),
    )
    print(
        json.dumps(
            {
                "output_dir": str(args.output_dir),
                "paired_threshold_differences": paired.to_dict("records"),
                "portfolio_summary": portfolio_summary.to_dict("records"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
