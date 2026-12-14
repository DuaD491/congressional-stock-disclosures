"""Independent cross-check of our portfolio simulator against vectorbt.

For three representative sweep cells we recompute the fills with OUR
`simulate_orders_with_capacity`, then replay exactly those orders in vectorbt
(`Portfolio.from_orders`) — same buy/sell dates, share counts, percentage fees,
flat fees, and one shared EUR 12,000 cash pot — and compare the two equity
curves. vectorbt knows nothing about our selection or capacity logic; it only
re-does the ACCOUNTING (cash movements, fees, mark-to-market), so agreement
verifies our bookkeeping with an engine written by someone else.

Replay construction: one synthetic column PER FILL (so each lot's shares and
exit date are exact), size=+shares at the buy close and -shares at the sell
close, `fees` = per-side bps, `fixed_fees` = per-side flat EUR,
`cash_sharing=True` across all columns, `call_seq='auto'` so same-day sells
free cash before buys (matching our exit-before-entry ordering).

Cells checked (from the pre-registered item-12 grid):
  2022 baseline 0bps+EUR0   (plain accounting)
  2022 baseline 5bps+EUR1   (both fee types)
  2025 queue    5bps+EUR1   (queued fills + fees, the busiest year)
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import vectorbt as vbt

from ml_core.datasets import load_combined_events
from ml_core.data_canon import (
    CANONICAL_ACTIVE_FEATURE_VARIANT,
    CANONICAL_SAME_CLOSE_TABLES,
    CANONICAL_VIX_TABLE,
    run_stamp,
)
from ml_core.portfolio import (
    build_price_lookup,
    load_prices,
    load_spy_prices,
    simulate_orders_with_capacity,
)
from portfolio_cost_capacity_sweep import CAPITAL, HOLD, MIN_PARTIAL, QUEUE_SESSIONS, build_intents
from traded_score_spike_analysis import select_traded

CELLS = (  # (year, capacity_mode, cost_bps, flat_fee)
    (2022, "baseline", 0.0, 0.0),
    (2022, "baseline", 5.0, 1.0),
    (2025, "queue", 5.0, 1.0),
)
DEFAULT_OUT_DIR = Path("generated_results/vectorbt_crosscheck")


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
    parser.add_argument(
        "--variant", default="baseline", choices=("baseline", "log1p")
    )
    parser.add_argument("--top-tickers", type=int, default=100)
    parser.add_argument("--top-names", type=int, default=50)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    return parser


def replay_in_vectorbt(fills, price_lookup, fill_keys, calendar, *, cost_bps, flat_fee, capital):
    """One column per fill; +shares at buy, -shares at sell; shared cash."""
    close = {}
    size = {}
    for i, (fill, key) in enumerate(zip(fills, fill_keys)):
        col = f"fill_{i}"
        series = price_lookup[key].reindex(calendar).ffill().bfill()
        close[col] = series
        s = pd.Series(0.0, index=calendar)
        buy_px = float(series.loc[fill["buy_date"]])
        shares = float(fill["notional"]) / buy_px
        s.loc[fill["buy_date"]] += shares
        s.loc[fill["sell_date"]] -= shares
        size[col] = s
    close_df = pd.DataFrame(close)
    size_df = pd.DataFrame(size)
    pf = vbt.Portfolio.from_orders(
        close=close_df,
        size=size_df,
        size_type="amount",
        direction="longonly",
        fees=cost_bps / 10000.0,
        fixed_fees=flat_fee,
        init_cash=capital,
        cash_sharing=True,
        group_by=True,
        call_seq="auto",
        freq="1D",
    )
    value = pf.value()
    if isinstance(value, pd.DataFrame):
        value = value.iloc[:, 0]
    return value


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    events = load_combined_events(args)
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
    intents = build_intents(sel)

    start_date = sel["entry_date"].min()
    end_date = sel["entry_date"].max() + pd.Timedelta(days=(HOLD + QUEUE_SESSIONS) * 2 + 45)
    historical_tickers = sorted(sel[sel["row_source"].ne("live_pipeline")]["ticker_normalized"].dropna().unique().tolist())
    live_ids = sel[sel["row_source"].eq("live_pipeline")]["security_id"].dropna().astype(int).unique().tolist()
    prices = load_prices(args.db_path, historical_tickers=historical_tickers, live_security_ids=live_ids,
                         start_date=start_date, end_date=end_date)
    price_lookup = build_price_lookup(prices)

    rows = []
    for year, capacity, cost_bps, flat_fee in CELLS:
        year_intents = intents[intents["test_year"] == year]
        y_start = year_intents["entry_date"].min()
        y_end = year_intents["entry_date"].max() + pd.Timedelta(days=(HOLD + QUEUE_SESSIONS) * 2 + 30)
        spy = load_spy_prices(args.db_path, y_start, y_end)
        calendar = spy.index

        equity, stats, fills = simulate_orders_with_capacity(
            year_intents, price_lookup, calendar,
            capital=CAPITAL, hold_days=HOLD, cost_bps=cost_bps, flat_fee=flat_fee,
            capacity_mode=capacity, queue_sessions=QUEUE_SESSIONS, min_partial_notional=MIN_PARTIAL,
        )
        # Each fill carries its own price_key, so the replay buys the exact
        # same instrument (an earlier date-matching heuristic was ambiguous:
        # all NYSE series share the trading calendar).
        fill_keys = [fill["price_key"] for fill in fills]

        vbt_value = replay_in_vectorbt(
            fills, price_lookup, fill_keys, calendar,
            cost_bps=cost_bps, flat_fee=flat_fee, capital=CAPITAL,
        )
        ours = equity.set_index("date")["equity"].astype(float)
        both = pd.concat([ours, vbt_value.rename("vbt")], axis=1, join="inner")
        diff = (both.iloc[:, 0] - both.iloc[:, 1]).abs()
        rows.append(
            {
                "cell": f"{year} {capacity} {int(cost_bps)}bps+{int(flat_fee)}eur",
                "fills": int(stats["filled"]),
                "our_ending_equity": float(ours.iloc[-1]),
                "vbt_ending_equity": float(vbt_value.iloc[-1]),
                "ending_diff_eur": float(ours.iloc[-1] - vbt_value.iloc[-1]),
                "max_abs_curve_diff_eur": float(diff.max()),
                "mean_abs_curve_diff_eur": float(diff.mean()),
                "match_within_1_cent": bool(diff.max() < 0.01),
            }
        )

    result = pd.DataFrame(rows)
    result.to_csv(args.output_dir / "vectorbt_crosscheck.csv", index=False)
    (args.output_dir / "vectorbt_crosscheck.html").write_text(
        build_html(result), encoding="utf-8"
    )
    run_config = run_stamp(
        tables={
            "historical": args.historical_table,
            "live": args.live_table,
            "vix": args.vix_table,
        },
        db_path=args.db_path,
        extra={
            "active_feature_variant": args.active_feature_variant,
            "start_test_year": args.start_test_year,
            "end_test_year": args.end_test_year,
            "model_variant": args.variant,
            "cells": [list(cell) for cell in CELLS],
            "vectorbt_version": vbt.__version__,
            "scope": "Independent replay of identical canonical fills to verify cash, fee, and mark-to-market accounting",
        },
    )
    (args.output_dir / "run_config.json").write_text(
        json.dumps(run_config, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"cells": result.to_dict("records"), "vectorbt_version": vbt.__version__,
                      "output_dir": str(args.output_dir)}, indent=2))


def build_html(result: pd.DataFrame) -> str:
    rows = "".join(
        f"<tr><td>{r.cell}</td><td class='num'>{r.fills}</td>"
        f"<td class='num'>{r.our_ending_equity:,.2f}</td><td class='num'>{r.vbt_ending_equity:,.2f}</td>"
        f"<td class='num'>{r.ending_diff_eur:+.4f}</td><td class='num'>{r.max_abs_curve_diff_eur:.4f}</td>"
        f"<td class='num'>{'<b>yes</b>' if r.match_within_1_cent else 'NO'}</td></tr>"
        for r in result.itertuples(index=False)
    )
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>vectorbt cross-check of the portfolio simulator</title>
<style>
:root{{--bg:#f4f6f9;--paper:#fff;--ink:#16212b;--muted:#5b6b7b;--line:#dce3ec;--head:#eef2f7;--warnbg:#fdf3df;--warnln:#caa53d;--warnink:#5c4a18}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--ink);font-family:"Segoe UI",Roboto,Arial,sans-serif;line-height:1.55}}
main{{max-width:920px;margin:0 auto;padding:34px 22px 64px}}h1{{font-size:24px;margin:0 0 4px}}.sub{{color:var(--muted);margin:0 0 16px}}
h2{{font-size:18px;margin:26px 0 6px;padding-bottom:5px;border-bottom:2px solid var(--line)}}p{{color:#33414f;max-width:880px}}
table{{width:100%;border-collapse:collapse;background:var(--paper);border:1px solid var(--line);border-radius:8px;overflow:hidden;font-size:13.5px;margin:12px 0}}
th,td{{padding:8px 10px;border-bottom:1px solid var(--line);text-align:left}}th{{background:var(--head);font-weight:700;font-size:12.5px}}
td.num,th.num{{text-align:right;font-variant-numeric:tabular-nums}}
.warn{{background:var(--warnbg);border:1px solid var(--warnln);border-left:5px solid var(--warnln);border-radius:8px;padding:12px 16px;margin:16px 0;color:var(--warnink)}}
code{{background:#eef2f7;border:1px solid var(--line);border-radius:5px;padding:1px 6px;font-size:12px}}
</style></head><body><main>
<h1>vectorbt cross-check of the portfolio simulator</h1>
<p class="sub">Same orders, independent engine &middot; three cells from the pre-registered cost &times; capacity grid</p>
<h2>What vectorbt is, in simple words</h2>
<p>Most backtesters walk through time one day at a time in Python, like a person flipping through a calendar. <b>vectorbt instead treats everything as big spreadsheets</b> (NumPy arrays): one giant table of prices, one of orders, one of cash — and processes whole columns at once with machine-compiled code (Numba). That makes it extremely fast at running thousands of strategy variants simultaneously, which is its main selling point.</p>
<p>Here we use it for something narrower: <code>Portfolio.from_orders</code> takes a list of already-decided orders — "buy these shares at this close, sell them 20 sessions later, pay these fees, all from one shared cash pot" — and replays them under vectorbt's own accounting. It knows nothing about our model or selection logic, so if its equity curve matches ours day by day, our bookkeeping (cash, fees, mark-to-market) is verified by an engine we didn't write.</p>
<h2>Results</h2>
<table><thead><tr><th>Cell</th><th class="num">Fills</th><th class="num">Our ending equity (EUR)</th><th class="num">vectorbt ending equity (EUR)</th>
<th class="num">Ending diff</th><th class="num">Max daily |diff|</th><th class="num">Match &lt; 1 cent?</th></tr></thead><tbody>{rows}</tbody></table>
<div class="warn"><b>Scope.</b> This verifies the ACCOUNTING given identical fills. Selection, thresholds, and the capacity/queue decisions are our logic by design and are tested separately (unit tests + exact reproduction of prior runs). vectorbt community edition; replay uses one column per fill (exact lot semantics), shared cash, sells before buys within a day.</div>
<p class="sub">Source: <code>ml/verify_sim_vs_vectorbt.py</code>. Data: <code>vectorbt_crosscheck.csv</code>.</p>
</main></body></html>"""


if __name__ == "__main__":
    main()
