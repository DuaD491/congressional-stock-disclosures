"""Cost and capacity sensitivity for one fixed GNB portfolio setup.

The pre-specified sensitivity grid contained:
  costs      {0bps+EUR0, 5bps+EUR0, 0bps+EUR1/side, 5bps+EUR1/side}
  capacity   {baseline drop, queue (retry <=5 stock sessions), cash_split
              (partial fills, min EUR 50)}
The later ``queue_half`` arm adds a fourth capacity mode, so the default driver
runs 16 cells. ``--include-slippage-stress`` appends 15 and 25 basis points
plus EUR 1 per side. The model, years, capital, and ticket sizes are command
line inputs; the archived first run used log1p GNB, EUR 12,000, EUR 250/500
tickets, and test years 2022 to 2026.
Signals/scores/thresholds identical everywhere — only friction and capacity
handling vary. The trade-matched SPY benchmark bears IDENTICAL costs; the
monthly-DCA benchmark stays cost-free (mismatch stated on the page).

The command line records the model variant, canonical input tables, capital,
ticket sizes, and complete-year boundary. Existing archived outputs retain the
original log1p, EUR 250/500, 2022-2026 design.
"""
import argparse
import html
import json
from pathlib import Path
from types import SimpleNamespace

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
    compute_risk_metrics,
    load_prices,
    load_spy_prices,
    price_key,
    simulate_orders_with_capacity,
    spy_monthly_dca_return,
    spy_trade_matched_return,
)
from traded_score_spike_analysis import select_traded

CAPITAL = 12000.0
P90_NOTIONAL = 250.0
P95_NOTIONAL = 500.0
HOLD = 20
QUEUE_SESSIONS = 5
MIN_PARTIAL = 50.0
COST_GRID = (  # (label, cost_bps, flat_fee_per_side)
    ("0bps+0eur", 0.0, 0.0),
    ("5bps+0eur", 5.0, 0.0),
    ("0bps+1eur", 0.0, 1.0),
    ("5bps+1eur", 5.0, 1.0),
)
SLIPPAGE_STRESS_COSTS = (
    ("15bps+1eur", 15.0, 1.0),
    ("25bps+1eur", 25.0, 1.0),
)
CAPACITY_GRID = ("baseline", "queue", "queue_half", "cash_split")


def selected_cost_grid(
    *, include_slippage_stress: bool = False
) -> tuple[tuple[str, float, float], ...]:
    """Return the archived grid, optionally with the two stress cells."""
    if include_slippage_stress:
        return COST_GRID + SLIPPAGE_STRESS_COSTS
    return COST_GRID


def build_intents(
    sel: pd.DataFrame,
    *,
    p90_notional: float = P90_NOTIONAL,
    p95_notional: float = P95_NOTIONAL,
) -> pd.DataFrame:
    if p90_notional <= 0 or p95_notional < p90_notional:
        raise ValueError("ticket sizes must satisfy 0 < q90 <= q95")
    intents = sel[["entry_date", "score", "band", "test_year"]].copy()
    intents["notional"] = (sel["band"] == "q95_plus").map(
        {True: float(p95_notional), False: float(p90_notional)}
    )
    intents["price_key"] = [price_key(r) for _, r in sel.iterrows()]
    return intents


def run_sweep(
    intents: pd.DataFrame,
    price_lookup: dict,
    *,
    db_path: str,
    capital: float = CAPITAL,
    costs: tuple[tuple[str, float, float], ...] = COST_GRID,
    capacities: tuple[str, ...] = CAPACITY_GRID,
) -> pd.DataFrame:
    if not costs:
        raise ValueError("cost grid cannot be empty")
    if not capacities:
        raise ValueError("capacity grid cannot be empty")
    labels = [label for label, _cost_bps, _flat_fee in costs]
    if len(labels) != len(set(labels)):
        raise ValueError("cost labels must be unique")
    rows = []
    for year, year_intents in intents.groupby("test_year"):
        start = year_intents["entry_date"].min()
        end = year_intents["entry_date"].max() + pd.Timedelta(days=(HOLD + QUEUE_SESSIONS) * 2 + 30)
        spy = load_spy_prices(db_path, start, end)
        if spy.empty:
            continue
        calendar = spy.index
        spy_year = load_spy_prices(
            db_path, pd.Timestamp(year=int(year), month=1, day=1), pd.Timestamp(year=int(year), month=12, day=31)
        )
        dca = spy_monthly_dca_return(spy_year, capital=capital)
        for cost_label, cost_bps, flat_fee in costs:
            for capacity in capacities:
                equity, stats, fills = simulate_orders_with_capacity(
                    year_intents,
                    price_lookup,
                    calendar,
                    capital=capital,
                    hold_days=HOLD,
                    cost_bps=cost_bps,
                    flat_fee=flat_fee,
                    capacity_mode=capacity,
                    queue_sessions=QUEUE_SESSIONS,
                    min_partial_notional=MIN_PARTIAL,
                )
                total_return = float(equity["equity"].iloc[-1] / capital - 1.0)
                risk = compute_risk_metrics(equity, benchmark_prices=spy)
                matched_ret, matched_n = spy_trade_matched_return(
                    spy=spy, filled_orders=fills, capital=capital, cost_bps=cost_bps, flat_fee=flat_fee
                )
                rows.append(
                    {
                        "test_year": int(year),
                        "cost": cost_label,
                        "capacity": capacity,
                        "total_return": total_return,
                        "excess_vs_dca_spy": total_return - dca,
                        "excess_vs_trade_matched_spy": total_return - matched_ret,
                        "sharpe": risk["sharpe"],
                        "max_drawdown": risk["max_drawdown"],
                        "information_ratio": risk["information_ratio"],
                        **stats,
                        "spy_trade_matched_orders": int(matched_n),
                        "spy_dca_return": dca,
                    }
                )
    return pd.DataFrame(rows)


def summarize(
    cells: pd.DataFrame,
    *,
    complete_through_year: int = 2025,
) -> pd.DataFrame:
    full = cells[cells["test_year"] <= complete_through_year]
    out = (
        full.groupby(["capacity", "cost"])
        .agg(
            mean_return=("total_return", "mean"),
            mean_excess_dca=("excess_vs_dca_spy", "mean"),
            mean_sharpe=("sharpe", "mean"),
            worst_drawdown=("max_drawdown", "min"),
            mean_ir=("information_ratio", "mean"),
            fills=("filled", "sum"),
            queue_fills=("filled_after_queue", "sum"),
            halved_fills=("filled_halved", "sum"),
            partial_fills=("filled_partial", "sum"),
            drops_cash=("dropped_cash", "sum"),
        )
        .reset_index()
        .sort_values(["capacity", "cost"])
    )
    return out


def build_html(
    summary: pd.DataFrame,
    cells: pd.DataFrame,
    *,
    variant: str = "baseline",
    capital: float = CAPITAL,
    p90_notional: float = P90_NOTIONAL,
    p95_notional: float = P95_NOTIONAL,
    start_test_year: int = 2020,
    complete_through_year: int = 2025,
) -> str:
    def pct(v, d=1):
        return "" if pd.isna(v) else f"{v*100:.{d}f}%"

    rows = "".join(
        f"<tr><td>{r.capacity}</td><td>{r.cost}</td>"
        f"<td class='num'>{pct(r.mean_return)}</td><td class='num'>{pct(r.mean_excess_dca)}</td>"
        f"<td class='num'>{r.mean_sharpe:.2f}</td><td class='num'>{pct(r.worst_drawdown)}</td>"
        f"<td class='num'>{r.mean_ir:.2f}</td>"
        f"<td class='num'>{int(r.fills)}</td><td class='num'>{int(r.queue_fills)}</td>"
        f"<td class='num'>{int(r.halved_fills)}</td>"
        f"<td class='num'>{int(r.partial_fills)}</td><td class='num'>{int(r.drops_cash)}</td></tr>"
        for r in summary.itertuples(index=False)
    )
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Cost and capacity sweep for a fixed GNB portfolio</title>
<style>
:root{{--bg:#f4f6f9;--paper:#fff;--ink:#16212b;--muted:#5b6b7b;--line:#dce3ec;--head:#eef2f7;--warnbg:#fdf3df;--warnln:#caa53d;--warnink:#5c4a18}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--ink);font-family:"Segoe UI",Roboto,Arial,sans-serif;line-height:1.5}}
main{{max-width:1060px;margin:0 auto;padding:34px 22px 64px}}h1{{font-size:24px;margin:0 0 4px}}.sub{{color:var(--muted);margin:0 0 16px}}
h2{{font-size:18px;margin:26px 0 6px;padding-bottom:5px;border-bottom:2px solid var(--line)}}p{{color:#33414f;max-width:940px}}
table{{width:100%;border-collapse:collapse;background:var(--paper);border:1px solid var(--line);border-radius:8px;overflow:hidden;font-size:13px;margin:12px 0}}
th,td{{padding:7px 9px;border-bottom:1px solid var(--line);text-align:left;white-space:nowrap}}th{{background:var(--head);font-weight:700;font-size:12px}}
td.num,th.num{{text-align:right;font-variant-numeric:tabular-nums}}
.warn{{background:var(--warnbg);border:1px solid var(--warnln);border-left:5px solid var(--warnln);border-radius:8px;padding:12px 16px;margin:16px 0;color:var(--warnink)}}
code{{background:#eef2f7;border:1px solid var(--line);border-radius:5px;padding:1px 5px;font-size:12px}}
</style></head><body><main>
<h1>Cost and capacity sweep for a fixed GNB portfolio</h1>
<p class="sub">GNB variant: {html.escape(variant)} &middot; identical signals, scores, and thresholds in every cell &middot; means over {start_test_year}&ndash;{complete_through_year} &middot; EUR {capital:,.0f} capital, EUR {p90_notional:,.0f}/{p95_notional:,.0f} tickets, 20-session hold</p>
<h2>How to read</h2>
<p><b>Costs</b>: per-side bps of traded notional plus a per-side flat EUR fee. On the smaller EUR {p90_notional:,.0f} ticket, a EUR 1 fee is {10_000.0 / p90_notional:.0f} bps. The trade-matched SPY benchmark pays the same costs; the monthly DCA excess uses a cost-free DCA. <b>Capacity</b>: <code>baseline</code> drops orders it cannot afford that day; <code>queue</code> retries them for up to 5 sessions at the actual later closes; <code>queue_half</code> halves competing queued tickets; and <code>cash_split</code> fills partially with available cash, subject to a EUR 50 minimum. Queue and split decisions use only the cash state and close available at that session.</p>
<h2>Summary grid (means over {start_test_year}&ndash;{complete_through_year})</h2>
<table><thead><tr><th>Capacity</th><th>Cost</th><th class="num">Mean return</th><th class="num">Mean excess (DCA)</th>
<th class="num">Mean Sharpe</th><th class="num">Worst DD</th><th class="num">Mean IR</th>
<th class="num">Fills</th><th class="num">Queue fills</th><th class="num">Halved</th><th class="num">Partials</th><th class="num">Cash drops</th></tr></thead>
<tbody>{rows}</tbody></table>
<div class="warn"><b>Read with care.</b> This is a descriptive sensitivity. Queue and split rules change which signals receive capital, so the cells do not contain identical filled trades.</div>
<p class="sub">Source: <code>ml/portfolio_cost_capacity_sweep.py</code>. Data: <code>sweep_cells.csv</code> (per cell-year), <code>sweep_summary.csv</code>.</p>
</main></body></html>"""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Pre-registered cost x capacity portfolio sweep.")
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
        "--variant", default="baseline", choices=("baseline", "log1p")
    )
    parser.add_argument("--capital", type=float, default=CAPITAL)
    parser.add_argument("--p90-notional", type=float, default=P90_NOTIONAL)
    parser.add_argument("--p95-notional", type=float, default=P95_NOTIONAL)
    parser.add_argument(
        "--include-slippage-stress",
        action="store_true",
        help="append 15bps+EUR1 and 25bps+EUR1 per-side cost cells",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    out = args.output_dir
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"refusing to overwrite non-empty result directory: {out}")
    out.mkdir(parents=True, exist_ok=True)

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
    events["entry_date"] = pd.to_datetime(events["entry_date"])

    sel = select_traded(
        events,
        start_test_year=args.start_test_year,
        end_test_year=args.end_test_year,
        top_tickers=args.top_tickers,
        top_names=args.top_names,
        variant=args.variant,
    )
    intents = build_intents(
        sel,
        p90_notional=args.p90_notional,
        p95_notional=args.p95_notional,
    )

    start_date = sel["entry_date"].min()
    end_date = sel["entry_date"].max() + pd.Timedelta(days=(HOLD + QUEUE_SESSIONS) * 2 + 45)
    historical_tickers = sorted(
        sel[sel["row_source"].ne("live_pipeline")]["ticker_normalized"].dropna().unique().tolist()
    )
    live_security_ids = (
        sel[sel["row_source"].eq("live_pipeline")]["security_id"].dropna().astype(int).unique().tolist()
        if "security_id" in sel.columns
        else []
    )
    prices = load_prices(
        args.db_path, historical_tickers=historical_tickers, live_security_ids=live_security_ids,
        start_date=start_date, end_date=end_date,
    )
    price_lookup = build_price_lookup(prices)

    costs = selected_cost_grid(
        include_slippage_stress=args.include_slippage_stress
    )
    cells = run_sweep(
        intents,
        price_lookup,
        db_path=args.db_path,
        capital=args.capital,
        costs=costs,
    )
    summary = summarize(
        cells,
        complete_through_year=args.complete_through_year,
    )

    cells.to_csv(out / "sweep_cells.csv", index=False)
    summary.to_csv(out / "sweep_summary.csv", index=False)
    (out / "cost_capacity_sweep.html").write_text(
        build_html(
            summary,
            cells,
            variant=args.variant,
            capital=args.capital,
            p90_notional=args.p90_notional,
            p95_notional=args.p95_notional,
            start_test_year=args.start_test_year,
            complete_through_year=args.complete_through_year,
        ),
        encoding="utf-8",
    )
    write_run_stamp(
        out / "run_config.json",
        run_stamp(
            tables={
                "historical": args.historical_table,
                "live": args.live_table,
                "vix": args.vix_table,
            },
            db_path=args.db_path,
            extra={
                "analysis": "cost and capacity sensitivity",
                "variant": args.variant,
                "active_feature_variant": args.active_feature_variant,
                "start_test_year": args.start_test_year,
                "end_test_year": args.end_test_year,
                "complete_through_year": args.complete_through_year,
                "capital": args.capital,
                "p90_notional": args.p90_notional,
                "p95_notional": args.p95_notional,
                "hold_sessions": HOLD,
                "include_slippage_stress": args.include_slippage_stress,
                "cost_grid": [
                    {
                        "label": label,
                        "basis_points_per_side": cost_bps,
                        "flat_eur_per_side": flat_fee,
                    }
                    for label, cost_bps, flat_fee in costs
                ],
            },
        ),
    )

    print(json.dumps({
        "selected_signals": int(len(intents)),
        "cells": int(len(cells)),
        "costs": [label for label, _bps, _fee in costs],
        "summary": summary.round(4).to_dict("records"),
        "output_dir": str(out),
    }, indent=2))


if __name__ == "__main__":
    main()
