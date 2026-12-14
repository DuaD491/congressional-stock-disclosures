"""Compare fixed GNB and XGBoost portfolios at standard and doubled sizing.

Canonical inputs:

- historical: ``ml_baseline_events_spycandidate``
- live: ``ml_live_events_spyclean``
- VIX: ``market_vix_daily_cboe``
- active feature variant: ``exact_trade_size_sector_unknown``

For test year Y, each fixed model is fitted through Y-2, q90/q95 thresholds
are derived from Y-1 validation scores, and Y is scored once. Models:

- ``gaussian_nb_log1p`` on the current GNB log1p matrix;
- ``xgboost`` on the generic separate-momentum matrix.

Each model is simulated at EUR 12,000 starting capital under:

- standard EUR 250/500 q90/q95 tickets;
- doubled EUR 500/1,000 tickets.

Entries use the next stock close after the event entry date, positions are
held 20 stock sessions, unaffordable orders are dropped, and costs are zero.
This is a retrospective 2020-2026 development comparison, not an untouched
holdout and not a validation-selected model choice.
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
from sklearn.base import clone

from compare_gnb_feature_variants import _fit_three_way
from ml_core.data_canon import (
    CANONICAL_ACTIVE_FEATURE_VARIANT,
    CANONICAL_SAME_CLOSE_TABLES,
    CANONICAL_VIX_TABLE,
    run_stamp,
    write_run_stamp,
)
from ml_core.datasets import load_combined_events, split_year_with_buckets
from ml_core.design import build_design_matrices
from ml_core.metrics import evaluate
from ml_core.models import model_specs, score_model
from ml_core.portfolio import (
    build_price_lookup,
    compute_risk_metrics,
    load_prices,
    load_spy_prices,
    simulate_orders_with_capacity,
    spy_monthly_dca_return,
)
from portfolio_cost_capacity_sweep import CAPITAL, HOLD, build_intents


TARGET_COL = "label_excess_20d"
RETURN_COL = "excess_return_20d"
MODELS = ("gaussian_nb_log1p", "xgboost")
SIZING = {
    "standard_250_500": 1.0,
    "doubled_500_1000": 2.0,
}
CALENDAR_SLACK_DAYS = 85


def select_by_validation_thresholds(
    test: pd.DataFrame,
    validation_scores: np.ndarray,
    test_scores: np.ndarray,
    *,
    test_year: int,
    model: str,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Select test rows using q90/q95 learned from validation scores only."""
    validation_scores = np.asarray(validation_scores, dtype=float)
    test_scores = np.asarray(test_scores, dtype=float)
    if len(test) != len(test_scores):
        raise ValueError("test score count does not match test rows")
    if validation_scores.size == 0 or not np.isfinite(validation_scores).all():
        raise ValueError("validation scores must be finite and non-empty")
    if not np.isfinite(test_scores).all():
        raise ValueError("test scores must be finite")
    q90 = float(np.quantile(validation_scores, 0.90))
    q95 = float(np.quantile(validation_scores, 0.95))
    keep = test_scores >= q90
    selected = test.loc[keep].copy()
    selected["score"] = test_scores[keep]
    selected["band"] = np.where(
        selected["score"] >= q95,
        "q95_plus",
        "q90_95",
    )
    selected["test_year"] = int(test_year)
    selected["model"] = model
    selected["val_q90"] = q90
    selected["val_q95"] = q95
    metrics = evaluate(
        test,
        test_scores,
        target_col=TARGET_COL,
        return_col=RETURN_COL,
    )
    return selected, {
        "test_year": int(test_year),
        "model": model,
        "test_rows": int(len(test)),
        "selected_signals": int(len(selected)),
        "val_q90": q90,
        "val_q95": q95,
        "auc": metrics["auc"],
        "top_decile_precision": metrics["precision_top_decile"],
        "top_decile_excess": metrics["mean_return_top_decile"],
    }


def score_year_models(
    events: pd.DataFrame,
    *,
    test_year: int,
    top_tickers: int,
    top_names: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit both fixed models and return selected rows plus ranking metrics."""
    split = split_year_with_buckets(
        events,
        test_year,
        top_tickers=top_tickers,
        top_names=top_names,
    )
    if split is None:
        return pd.DataFrame(), pd.DataFrame()
    train, validation, test = split
    selected_parts: list[pd.DataFrame] = []
    metric_rows: list[dict[str, object]] = []

    val_scores, test_scores, _val_metrics, _test_metrics, _feature_count = (
        _fit_three_way("log1p", train, validation, test)
    )
    selected, metrics = select_by_validation_thresholds(
        test,
        val_scores,
        test_scores,
        test_year=test_year,
        model="gaussian_nb_log1p",
    )
    selected_parts.append(selected)
    metric_rows.append(metrics)

    models = dict(model_specs())
    if "xgboost" not in models:
        raise RuntimeError("xgboost is not installed in the active environment")
    train_x, val_x, test_x, _feature_names = build_design_matrices(
        train,
        validation,
        test,
        feature_mode="separate_momentum",
    )
    xgb = clone(models["xgboost"])
    xgb.fit(train_x[:, 1:], train[TARGET_COL].to_numpy(dtype=int))
    val_scores = score_model(xgb, val_x[:, 1:])
    test_scores = score_model(xgb, test_x[:, 1:])
    selected, metrics = select_by_validation_thresholds(
        test,
        val_scores,
        test_scores,
        test_year=test_year,
        model="xgboost",
    )
    selected_parts.append(selected)
    metric_rows.append(metrics)
    return (
        pd.concat(selected_parts, ignore_index=True),
        pd.DataFrame(metric_rows),
    )


def build_sizing_intents(selected: pd.DataFrame) -> pd.DataFrame:
    """Create standard and doubled intents without changing model selections."""
    parts: list[pd.DataFrame] = []
    for model, model_selected in selected.groupby("model", sort=False):
        base = build_intents(model_selected).reset_index(drop=True)
        base["intent_id"] = np.arange(len(base), dtype=int)
        base["model"] = model
        for sizing, multiplier in SIZING.items():
            arm = base.copy()
            arm["sizing"] = sizing
            arm["setup"] = f"{model}__{sizing}"
            arm["notional"] *= multiplier
            parts.append(arm)
    if not parts:
        raise ValueError("no model selections available for portfolio")
    return pd.concat(parts, ignore_index=True)


def run_year_portfolios(
    intents: pd.DataFrame,
    price_lookup: dict[tuple[str, object], pd.Series],
    calendar: pd.DatetimeIndex,
    *,
    test_year: int,
    capital: float,
    spy_return: float,
) -> pd.DataFrame:
    """Simulate every model/sizing arm on one shared annual calendar."""
    rows: list[dict[str, object]] = []
    for (model, sizing), arm in intents.groupby(["model", "sizing"], sort=True):
        equity, stats, _fills = simulate_orders_with_capacity(
            arm,
            price_lookup,
            calendar,
            capital=capital,
            hold_days=HOLD,
            cost_bps=0.0,
            flat_fee=0.0,
            capacity_mode="baseline",
        )
        if equity.empty:
            raise ValueError(f"{test_year} {model} {sizing}: empty equity path")
        total_return = float(equity["equity"].iloc[-1] / capital - 1.0)
        fills = int(stats["filled"])
        cash_drops = int(stats["dropped_cash"])
        risk = compute_risk_metrics(equity)
        rows.append(
            {
                "test_year": int(test_year),
                "model": model,
                "sizing": sizing,
                "signals": int(len(arm)),
                "fills": fills,
                "cash_drops": cash_drops,
                "captured_signal_share": (
                    fills / (fills + cash_drops)
                    if fills + cash_drops
                    else float("nan")
                ),
                "profit_eur": total_return * capital,
                "portfolio_return": total_return,
                "spy_monthly_dca_return": float(spy_return),
                "excess_vs_monthly_spy": total_return - spy_return,
                "sharpe": risk["sharpe"],
                "max_drawdown": risk["max_drawdown"],
                "avg_open_positions": float(equity["open_positions"].mean()),
            }
        )
    return pd.DataFrame(rows)


def summarize_portfolios(
    yearly: pd.DataFrame, *, complete_through_year: int
) -> pd.DataFrame:
    complete = yearly[yearly["test_year"] <= complete_through_year]
    return (
        complete.groupby(["model", "sizing"], as_index=False)
        .agg(
            years=("test_year", "nunique"),
            signals=("signals", "sum"),
            fills=("fills", "sum"),
            cash_drops=("cash_drops", "sum"),
            captured_signal_share=("captured_signal_share", "mean"),
            mean_profit_eur=("profit_eur", "mean"),
            mean_return=("portfolio_return", "mean"),
            median_return=("portfolio_return", "median"),
            mean_spy=("spy_monthly_dca_return", "mean"),
            mean_excess=("excess_vs_monthly_spy", "mean"),
            positive_excess_years=(
                "excess_vs_monthly_spy",
                lambda values: int((values > 0).sum()),
            ),
            mean_sharpe=("sharpe", "mean"),
            worst_drawdown=("max_drawdown", "min"),
            mean_open_positions=("avg_open_positions", "mean"),
        )
        .sort_values(["model", "sizing"])
        .reset_index(drop=True)
    )


def summarize_rankings(
    metrics: pd.DataFrame, *, complete_through_year: int
) -> pd.DataFrame:
    complete = metrics[metrics["test_year"] <= complete_through_year]
    return (
        complete.groupby("model", as_index=False)
        .agg(
            years=("test_year", "nunique"),
            mean_auc=("auc", "mean"),
            mean_top_decile_precision=("top_decile_precision", "mean"),
            mean_top_decile_excess=("top_decile_excess", "mean"),
            positive_top_decile_years=(
                "top_decile_excess",
                lambda values: int((values > 0).sum()),
            ),
        )
        .sort_values("mean_top_decile_excess", ascending=False)
        .reset_index(drop=True)
    )


def sizing_deltas(summary: pd.DataFrame) -> pd.DataFrame:
    """Return doubled-minus-standard changes for each model."""
    standard = summary[summary["sizing"].eq("standard_250_500")].drop(
        columns="sizing"
    )
    doubled = summary[summary["sizing"].eq("doubled_500_1000")].drop(
        columns="sizing"
    )
    merged = standard.merge(
        doubled,
        on="model",
        suffixes=("_standard", "_doubled"),
        validate="one_to_one",
    )
    for metric in [
        "fills",
        "cash_drops",
        "captured_signal_share",
        "mean_profit_eur",
        "mean_return",
        "mean_excess",
        "mean_sharpe",
        "worst_drawdown",
        "mean_open_positions",
    ]:
        merged[f"delta_{metric}"] = (
            merged[f"{metric}_doubled"] - merged[f"{metric}_standard"]
        )
    return merged


def _format_table(frame: pd.DataFrame) -> str:
    display = frame.copy()
    for column in display:
        if any(
            token in column
            for token in (
                "return",
                "excess",
                "drawdown",
                "mean_spy",
                "precision",
                "auc",
                "captured_signal_share",
            )
        ):
            display[column] = display[column].map(
                lambda value: "" if pd.isna(value) else f"{value:.2%}"
            )
        elif "profit_eur" in column:
            display[column] = display[column].map(lambda value: f"{value:,.2f}")
    return display.to_html(index=False, border=0, escape=True)


def render_html(
    ranking_summary: pd.DataFrame,
    portfolio_summary: pd.DataFrame,
    deltas: pd.DataFrame,
    ranking_yearly: pd.DataFrame,
    portfolio_yearly: pd.DataFrame,
) -> str:
    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>GNB versus XGBoost portfolio and sizing comparison</title>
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
<h1>GNB versus XGBoost: standard and doubled tickets</h1>
<p>Generated {html.escape(generated)}. Clean canonical data; complete
2020&ndash;2025 summarized; partial 2026 separate.</p>
<div class="note"><b>Fair comparison:</b> each fixed model trains through Y-2,
sets q90/q95 thresholds from Y-1, and scores Y once. Both sizing arms start
with EUR 12,000. Doubling means EUR 500/1,000 instead of EUR 250/500; it does
not add capital.</div>
<section><h2>Model ranking before portfolio constraints</h2>
{_format_table(ranking_summary)}</section>
<section><h2>Portfolio result</h2>
{_format_table(portfolio_summary)}</section>
<section><h2>What doubling changes</h2>
<p>Every delta is doubled minus standard for the same model.</p>
{_format_table(deltas)}</section>
<section><h2>Ranking metrics by year</h2>
{_format_table(ranking_yearly)}</section>
<section><h2>Portfolio result by year</h2>
{_format_table(portfolio_yearly)}</section>
<div class="note warn"><b>Limits:</b> 2020&ndash;2026 are retrospective
development years. The comparison does not select a winning model from an
untouched holdout. Doubling exposure can mechanically raise both return and
loss magnitude while reducing fills. Costs, taxes, FX, liquidity, and market
impact remain excluded.</div>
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
    events = events[events["entry_date"].notna()].copy()
    events["entry_date"] = pd.to_datetime(events["entry_date"], errors="raise")
    selected_parts: list[pd.DataFrame] = []
    metric_parts: list[pd.DataFrame] = []
    for year in range(args.start_test_year, args.end_test_year + 1):
        print(f"[models] test year {year}", flush=True)
        selected, metrics = score_year_models(
            events,
            test_year=year,
            top_tickers=args.top_tickers,
            top_names=args.top_names,
        )
        if selected.empty:
            continue
        selected_parts.append(selected)
        metric_parts.append(metrics)
    if not selected_parts:
        raise SystemExit("no feasible model years")
    selected = pd.concat(selected_parts, ignore_index=True)
    ranking_yearly = pd.concat(metric_parts, ignore_index=True)
    intents = build_sizing_intents(selected)

    start_date = pd.Timestamp(selected["entry_date"].min())
    end_date = pd.Timestamp(selected["entry_date"].max()) + pd.Timedelta(
        days=CALENDAR_SLACK_DAYS
    )
    historical_tickers = sorted(
        selected[selected["row_source"].ne("live_pipeline")][
            "ticker_normalized"
        ]
        .dropna()
        .unique()
        .tolist()
    )
    live_security_ids = (
        selected[selected["row_source"].eq("live_pipeline")]["security_id"]
        .dropna()
        .astype(int)
        .unique()
        .tolist()
        if "security_id" in selected.columns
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
    for year, year_intents in intents.groupby("test_year", sort=True):
        calendar = load_spy_prices(
            args.db_path,
            year_intents["entry_date"].min(),
            year_intents["entry_date"].max()
            + pd.Timedelta(days=CALENDAR_SLACK_DAYS),
        ).index
        spy_year = load_spy_prices(
            args.db_path,
            pd.Timestamp(year=int(year), month=1, day=1),
            pd.Timestamp(year=int(year), month=12, day=31),
        )
        spy_return = spy_monthly_dca_return(spy_year, capital=args.capital)
        portfolio_parts.append(
            run_year_portfolios(
                year_intents,
                price_lookup,
                calendar,
                test_year=int(year),
                capital=args.capital,
                spy_return=spy_return,
            )
        )
        print(f"[portfolio] completed {int(year)}", flush=True)
    portfolio_yearly = pd.concat(portfolio_parts, ignore_index=True)
    ranking_summary = summarize_rankings(
        ranking_yearly,
        complete_through_year=args.complete_through_year,
    )
    portfolio_summary = summarize_portfolios(
        portfolio_yearly,
        complete_through_year=args.complete_through_year,
    )
    deltas = sizing_deltas(portfolio_summary)

    ranking_yearly.to_csv(args.output_dir / "ranking_yearly.csv", index=False)
    ranking_summary.to_csv(args.output_dir / "ranking_summary.csv", index=False)
    portfolio_yearly.to_csv(
        args.output_dir / "portfolio_yearly.csv", index=False
    )
    portfolio_summary.to_csv(
        args.output_dir / "portfolio_summary.csv", index=False
    )
    deltas.to_csv(args.output_dir / "sizing_deltas.csv", index=False)
    (args.output_dir / "gnb_xgboost_portfolio_comparison.html").write_text(
        render_html(
            ranking_summary,
            portfolio_summary,
            deltas,
            ranking_yearly,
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
                "analysis": "fixed GNB and XGBoost standard/doubled portfolio",
                "active_feature_variant": args.active_feature_variant,
                "models": list(MODELS),
                "xgboost_matrix": "generic_separate_momentum",
                "fit_rule": "train through Y-2; thresholds Y-1; test Y once",
                "capital": args.capital,
                "sizing": {
                    "standard": [250, 500],
                    "doubled": [500, 1000],
                },
                "hold_sessions": HOLD,
                "costs": 0.0,
                "complete_through_year": args.complete_through_year,
                "warning": "retrospective development-year comparison",
            },
        ),
    )
    print(
        json.dumps(
            {
                "output_dir": str(args.output_dir),
                "ranking_summary": ranking_summary.to_dict("records"),
                "portfolio_summary": portfolio_summary.to_dict("records"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
