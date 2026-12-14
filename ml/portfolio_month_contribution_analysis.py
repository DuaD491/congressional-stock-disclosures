"""Attribute one fixed GNB portfolio setup to filing months.

Canonical inputs:

- historical: ``ml_baseline_events_spycandidate``
- live: ``ml_live_events_spyclean``
- VIX: ``market_vix_daily_cboe``
- active feature variant: ``exact_trade_size_sector_unknown``

For outer year Y, fit on years through Y-2, derive q90/q95 score thresholds
from Y-1, score Y, enter at the next stock close after the event entry date,
hold 20 stock sessions, and drop unaffordable orders. The command line records
the GNB variant and ticket sizes used by the run.

Two month effects are reported:

1. Direct contribution: realized P&L of orders actually filled in the full
   portfolio, grouped by the disclosure's filing month. These contributions
   add exactly to the full portfolio return.
2. Leave-one-month-out effect: full portfolio return minus the return after
   deleting that month's intents and rerunning cash allocation. This includes
   replacement fills made possible by freed cash and is therefore not additive.

This is retrospective descriptive attribution, not model selection or causal
evidence. Partial 2026 is reported separately.

Run from the repository root:

    PYTHONPATH=ml .venv/bin/python -u \
      ml/portfolio_month_contribution_analysis.py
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
from ml_core.portfolio import (
    build_price_lookup,
    load_prices,
    load_spy_prices,
    simulate_orders_with_capacity,
)
from portfolio_cost_capacity_sweep import (
    CAPITAL,
    HOLD,
    P90_NOTIONAL,
    P95_NOTIONAL,
    build_intents,
)
from traded_score_spike_analysis import select_traded

MONTH_NAMES = {
    1: "Jan",
    2: "Feb",
    3: "Mar",
    4: "Apr",
    5: "May",
    6: "Jun",
    7: "Jul",
    8: "Aug",
    9: "Sep",
    10: "Oct",
    11: "Nov",
    12: "Dec",
}
CALENDAR_SLACK_DAYS = 85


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
        "--active-feature-variant", default=CANONICAL_ACTIVE_FEATURE_VARIANT
    )
    parser.add_argument("--start-test-year", type=int, default=2020)
    parser.add_argument("--end-test-year", type=int, default=2025)
    parser.add_argument("--complete-through-year", type=int, default=2025)
    parser.add_argument("--top-tickers", type=int, default=100)
    parser.add_argument("--top-names", type=int, default=50)
    parser.add_argument("--capital", type=float, default=CAPITAL)
    parser.add_argument(
        "--gnb-variant", default="baseline", choices=("baseline", "log1p")
    )
    parser.add_argument("--p90-notional", type=float, default=P90_NOTIONAL)
    parser.add_argument("--p95-notional", type=float, default=P95_NOTIONAL)
    parser.add_argument("--output-dir")
    return parser


def attach_intent_metadata(
    selected: pd.DataFrame,
    *,
    p90_notional: float = P90_NOTIONAL,
    p95_notional: float = P95_NOTIONAL,
) -> pd.DataFrame:
    """Build standard portfolio intents and retain filing-month identity."""
    selected = selected.reset_index(drop=True).copy()
    selected["filed_date"] = pd.to_datetime(
        selected["filed_date"], errors="coerce"
    )
    if selected["filed_date"].isna().any():
        raise ValueError("selected trades contain invalid filed_date values")
    intents = build_intents(
        selected,
        p90_notional=p90_notional,
        p95_notional=p95_notional,
    ).reset_index(drop=True)
    intents["intent_id"] = np.arange(len(intents), dtype=int)
    intents["filed_month"] = selected["filed_date"].dt.month.astype(int)
    return intents


def filled_order_pnl(
    fills: list[dict[str, object]],
    price_lookup: dict[tuple[str, object], pd.Series],
) -> pd.DataFrame:
    """Calculate zero-cost realized P&L for each filled order."""
    rows: list[dict[str, object]] = []
    for fill in fills:
        key = fill["price_key"]
        series = price_lookup[key]
        buy_date = pd.Timestamp(fill["buy_date"])
        sell_date = pd.Timestamp(fill["sell_date"])
        buy_price = float(series.loc[buy_date])
        sell_price = float(series.loc[sell_date])
        notional = float(fill["notional"])
        rows.append(
            {
                "intent_id": int(fill["intent_id"]),
                "buy_date": buy_date,
                "sell_date": sell_date,
                "notional": notional,
                "buy_price": buy_price,
                "sell_price": sell_price,
                "pnl_eur": notional * (sell_price / buy_price - 1.0),
            }
        )
    return pd.DataFrame(rows)


def analyze_year_months(
    intents: pd.DataFrame,
    price_lookup: dict[tuple[str, object], pd.Series],
    calendar: pd.DatetimeIndex,
    *,
    test_year: int,
    capital: float,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Run the full book and twelve leave-one-month-out counterfactuals."""
    required = {"intent_id", "filed_month", "entry_date", "score", "notional", "price_key"}
    missing = sorted(required - set(intents.columns))
    if missing:
        raise ValueError(f"intents missing required columns: {missing}")
    if intents["intent_id"].duplicated().any():
        raise ValueError("intent_id must be unique")

    equity, stats, fills = simulate_orders_with_capacity(
        intents,
        price_lookup,
        calendar,
        capital=capital,
        hold_days=HOLD,
        capacity_mode="baseline",
    )
    if equity.empty:
        raise ValueError(f"{test_year}: full portfolio produced no equity path")
    full_return = float(equity["equity"].iloc[-1] / capital - 1.0)

    pnl = filled_order_pnl(fills, price_lookup)
    metadata = intents[["intent_id", "filed_month"]]
    if not pnl.empty:
        pnl = pnl.merge(metadata, on="intent_id", how="left", validate="one_to_one")
        if pnl["filed_month"].isna().any():
            raise AssertionError("filled order could not be mapped to filing month")
    direct_pnl = (
        pnl.groupby("filed_month")["pnl_eur"].agg(["sum", "count"]).to_dict("index")
        if not pnl.empty
        else {}
    )
    direct_total = float(pnl["pnl_eur"].sum()) if not pnl.empty else 0.0
    if not np.isclose(direct_total / capital, full_return, atol=1e-10):
        raise AssertionError("filled-order P&L does not reproduce portfolio return")

    rows: list[dict[str, object]] = []
    for month in range(1, 13):
        without = intents[intents["filed_month"] != month]
        without_equity, without_stats, _without_fills = simulate_orders_with_capacity(
            without,
            price_lookup,
            calendar,
            capital=capital,
            hold_days=HOLD,
            capacity_mode="baseline",
        )
        without_return = float(without_equity["equity"].iloc[-1] / capital - 1.0)
        month_direct = direct_pnl.get(month, {"sum": 0.0, "count": 0})
        rows.append(
            {
                "test_year": int(test_year),
                "filed_month": month,
                "month": MONTH_NAMES[month],
                "signals": int((intents["filed_month"] == month).sum()),
                "full_book_fills": int(month_direct["count"]),
                "direct_pnl_eur": float(month_direct["sum"]),
                "direct_return_contribution": float(month_direct["sum"] / capital),
                "full_portfolio_return": full_return,
                "return_without_month": without_return,
                "leave_one_month_out_effect": full_return - without_return,
                "fills_without_month": int(without_stats["filled"]),
                "replacement_fill_change": int(
                    without_stats["filled"]
                    - (int(stats["filled"]) - int(month_direct["count"]))
                ),
            }
        )

    monthly = pd.DataFrame(rows)
    if not np.isclose(
        monthly["direct_return_contribution"].sum(),
        full_return,
        atol=1e-10,
    ):
        raise AssertionError("monthly direct contributions do not sum to full return")
    summary = {
        "test_year": int(test_year),
        "signals": int(len(intents)),
        "fills": int(stats["filled"]),
        "cash_drops": int(stats["dropped_cash"]),
        "unpriceable": int(stats["dropped_unpriceable"]),
        "portfolio_return": full_return,
        "profit_eur": direct_total,
        "largest_direct_month": str(
            monthly.loc[monthly["direct_pnl_eur"].idxmax(), "month"]
        ),
        "largest_direct_pnl_eur": float(monthly["direct_pnl_eur"].max()),
        "largest_marginal_month": str(
            monthly.loc[monthly["leave_one_month_out_effect"].idxmax(), "month"]
        ),
        "largest_marginal_effect": float(
            monthly["leave_one_month_out_effect"].max()
        ),
    }
    return monthly, summary


def summarize_months(
    monthly: pd.DataFrame, *, complete_through_year: int
) -> pd.DataFrame:
    """Equal-year month effects, including explicit zero-contribution months."""
    complete = monthly[monthly["test_year"] <= complete_through_year]
    return (
        complete.groupby(["filed_month", "month"], as_index=False)
        .agg(
            years=("test_year", "nunique"),
            signals=("signals", "sum"),
            fills=("full_book_fills", "sum"),
            mean_direct_pnl_eur=("direct_pnl_eur", "mean"),
            total_direct_pnl_eur=("direct_pnl_eur", "sum"),
            mean_direct_return_contribution=(
                "direct_return_contribution",
                "mean",
            ),
            mean_leave_one_month_out_effect=(
                "leave_one_month_out_effect",
                "mean",
            ),
            positive_direct_years=(
                "direct_return_contribution",
                lambda values: int((values > 0).sum()),
            ),
            positive_marginal_years=(
                "leave_one_month_out_effect",
                lambda values: int((values > 0).sum()),
            ),
            mean_replacement_fill_change=("replacement_fill_change", "mean"),
        )
        .sort_values("filed_month")
        .reset_index(drop=True)
    )


def render_html(
    yearly: pd.DataFrame,
    monthly: pd.DataFrame,
    summary: pd.DataFrame,
    *,
    complete_through_year: int,
    gnb_variant: str = "baseline",
    capital: float = CAPITAL,
    p90_notional: float = P90_NOTIONAL,
    p95_notional: float = P95_NOTIONAL,
) -> str:
    display_summary = summary.copy()
    for col in [
        "mean_direct_return_contribution",
        "mean_leave_one_month_out_effect",
    ]:
        display_summary[col] = display_summary[col].map(lambda x: f"{x:.2%}")
    display_summary["mean_direct_pnl_eur"] = display_summary[
        "mean_direct_pnl_eur"
    ].map(lambda x: f"{x:,.2f}")
    display_summary["total_direct_pnl_eur"] = display_summary[
        "total_direct_pnl_eur"
    ].map(lambda x: f"{x:,.2f}")

    display_yearly = yearly.copy()
    display_yearly["portfolio_return"] = display_yearly["portfolio_return"].map(
        lambda x: f"{x:.2%}"
    )
    display_yearly["profit_eur"] = display_yearly["profit_eur"].map(
        lambda x: f"{x:,.2f}"
    )
    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>Portfolio contribution by filing month</title>
<style>
body{{font-family:Arial,sans-serif;color:#10233f;background:#f5f7fa;margin:0;padding:28px}}
main{{max-width:1300px;margin:auto;background:white;padding:28px}}
h1,h2{{color:#0c274b}} table{{border-collapse:collapse;width:100%;font-size:14px}}
th,td{{border-bottom:1px solid #d8e0e9;padding:9px;text-align:right}}
th:first-child,td:first-child,th:nth-child(2),td:nth-child(2){{text-align:left}}
th{{background:#e9eef4}} .note{{border-left:4px solid #16745b;padding:12px 16px;background:#eef8f4}}
.warn{{border-left-color:#b56a00;background:#fff6e7}} code{{background:#eef2f6;padding:2px 5px}}
</style></head><body><main>
<h1>How filing months affect the fixed GNB portfolio</h1>
<p>Generated {html.escape(generated)}. Fixed Gaussian NB variant
<code>{html.escape(gnb_variant)}</code>; train through Y-2, validation
thresholds from Y-1, test Y once; EUR {capital:,.0f} capital; EUR
{p90_notional:,.0f}/{p95_notional:,.0f} positions; 20 stock sessions; zero transaction costs; unaffordable
orders are dropped.</p>
<div class="note"><b>Direct contribution</b> is the realized profit from orders
that were filled in the complete portfolio. It adds exactly to portfolio
return. <b>Leave-one-month-out effect</b> is full return minus return after
removing that month and rerunning cash allocation. It includes replacement
fills and therefore does not add across months.</div>
<div class="note warn"><b>Interpretation:</b> this is retrospective attribution,
not causal evidence that a month or political event creates returns. Complete
years end at {complete_through_year}; partial 2026 is separate.</div>
<h2>Complete-year month summary</h2>
{display_summary.to_html(index=False, escape=True)}
<h2>Yearly portfolio</h2>
{display_yearly.to_html(index=False, escape=True)}
<h2>Detailed year-month output</h2>
<p>See <code>year_month_portfolio_contributions.csv</code>. It contains all
12 months for every year, including explicit zero-contribution months.</p>
</main></body></html>"""


def main() -> None:
    args = build_parser().parse_args()
    if args.output_dir:
        output = Path(args.output_dir)
    else:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        output = Path(
            "generated_results"
        ) / f"portfolio_month_contributions_2020_2026_{stamp}"
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {output}")
    output.mkdir(parents=True)

    tables = {
        "historical": args.historical_table,
        "live": args.live_table,
        "vix": args.vix_table,
    }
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

    selected = select_traded(
        events,
        start_test_year=args.start_test_year,
        end_test_year=args.end_test_year,
        top_tickers=args.top_tickers,
        top_names=args.top_names,
        variant=args.gnb_variant,
    )
    intents = attach_intent_metadata(
        selected,
        p90_notional=args.p90_notional,
        p95_notional=args.p95_notional,
    )

    start_date = selected["entry_date"].min()
    end_date = selected["entry_date"].max() + pd.Timedelta(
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

    monthly_parts: list[pd.DataFrame] = []
    yearly_rows: list[dict[str, object]] = []
    for year, year_intents in intents.groupby("test_year", sort=True):
        calendar = load_spy_prices(
            args.db_path,
            year_intents["entry_date"].min(),
            year_intents["entry_date"].max()
            + pd.Timedelta(days=CALENDAR_SLACK_DAYS),
        ).index
        if calendar.empty:
            raise ValueError(f"{year}: no SPY calendar available")
        month_rows, year_row = analyze_year_months(
            year_intents,
            price_lookup,
            calendar,
            test_year=int(year),
            capital=args.capital,
        )
        monthly_parts.append(month_rows)
        yearly_rows.append(year_row)
        print(
            json.dumps(
                {
                    "year": int(year),
                    "return": year_row["portfolio_return"],
                    "largest_direct_month": year_row["largest_direct_month"],
                }
            ),
            flush=True,
        )

    monthly = pd.concat(monthly_parts, ignore_index=True)
    yearly = pd.DataFrame(yearly_rows)
    summary = summarize_months(
        monthly, complete_through_year=args.complete_through_year
    )
    monthly.to_csv(output / "year_month_portfolio_contributions.csv", index=False)
    yearly.to_csv(output / "yearly_portfolio.csv", index=False)
    summary.to_csv(output / "month_summary.csv", index=False)
    (output / "portfolio_month_contributions.html").write_text(
        render_html(
            yearly,
            monthly,
            summary,
            complete_through_year=args.complete_through_year,
            gnb_variant=args.gnb_variant,
            capital=args.capital,
            p90_notional=args.p90_notional,
            p95_notional=args.p95_notional,
        ),
        encoding="utf-8",
    )
    config = run_stamp(
        tables=tables,
        db_path=args.db_path,
        extra={
            "protocol": "fixed GNB portfolio month attribution",
            "gnb_variant": args.gnb_variant,
            "active_feature_variant": args.active_feature_variant,
            "fit_rule": "train through Y-2; thresholds Y-1; test Y once",
            "capital": args.capital,
            "p90_notional": args.p90_notional,
            "p95_notional": args.p95_notional,
            "hold_sessions": HOLD,
            "costs": 0.0,
            "capacity_mode": "baseline drop",
            "complete_through_year": args.complete_through_year,
            "warning": "retrospective descriptive attribution; partial 2026 separate",
        },
    )
    write_run_stamp(output / "run_config.json", config)
    print(
        json.dumps(
            {
                "output_dir": str(output),
                "selected_signals": int(len(intents)),
                "full_year_mean_return": float(
                    yearly.loc[
                        yearly["test_year"] <= args.complete_through_year,
                        "portfolio_return",
                    ].mean()
                ),
                "december": summary.loc[
                    summary["filed_month"] == 12
                ].to_dict("records")[0],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
