"""Capital-scaling diagnostic for one fixed GNB selection.

The model, validation thresholds, q90/q95 bands, ticket sizes, 20-session hold,
costs, and capacity rules are fixed within a run. Only starting capital changes.

Pre-specified capital grid:
  capital  {6k, 12k, 24k, 48k, 1e9 (operationally unbounded)}
  capacity {baseline, queue with five retry sessions}
  costs    5 bps + EUR 1 per side
"""

from __future__ import annotations

import argparse
import html
import json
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
    compute_risk_metrics,
    load_prices,
    load_spy_prices,
    simulate_orders_with_capacity,
)
from portfolio_cost_capacity_sweep import (
    HOLD,
    QUEUE_SESSIONS,
    build_intents,
)
from traded_score_spike_analysis import select_traded


COST_BPS = 5.0
FLAT_FEE_PER_SIDE = 1.0
FULL_YEAR_MAX = 2025
CAPITAL_GRID = (
    ("EUR 6,000", 6_000.0),
    ("EUR 12,000", 12_000.0),
    ("EUR 24,000", 24_000.0),
    ("EUR 48,000", 48_000.0),
    ("unbounded", 1_000_000_000.0),
)
CAPACITY_MODES = ("baseline", "queue")


def captured_signal_share(filled: int, dropped_cash: int) -> float:
    """Share requested by the pre-registration; excludes unpriceable intents."""
    denominator = int(filled) + int(dropped_cash)
    return float(filled / denominator) if denominator else float("nan")


def simulate_capital_grid_for_year(
    year_intents: pd.DataFrame,
    price_lookup: dict,
    spy: pd.Series,
    *,
    test_year: int,
    capital_grid: tuple[tuple[str, float], ...] = CAPITAL_GRID,
    capacity_modes: tuple[str, ...] = CAPACITY_MODES,
) -> pd.DataFrame:
    """Run the fixed grid for one year; isolated for DB-free unit tests."""
    if spy.empty:
        raise ValueError("SPY series is required for capital-scaling risk metrics")
    calendar = pd.DatetimeIndex(spy.index)
    rows: list[dict[str, object]] = []
    for capital_order, (capital_label, capital) in enumerate(capital_grid):
        for capacity_mode in capacity_modes:
            equity, stats, _fills = simulate_orders_with_capacity(
                year_intents,
                price_lookup,
                calendar,
                capital=capital,
                hold_days=HOLD,
                cost_bps=COST_BPS,
                flat_fee=FLAT_FEE_PER_SIDE,
                capacity_mode=capacity_mode,
                queue_sessions=QUEUE_SESSIONS,
            )
            if equity.empty:
                raise ValueError(f"empty equity curve for {test_year} {capital_label}")
            ending_equity = float(equity["equity"].iloc[-1])
            risk = compute_risk_metrics(equity, benchmark_prices=spy)
            rows.append(
                {
                    "test_year": int(test_year),
                    "capital_order": int(capital_order),
                    "capital_label": capital_label,
                    "capital_eur": float(capital),
                    "capacity_mode": capacity_mode,
                    "cost_bps": COST_BPS,
                    "flat_fee_per_side_eur": FLAT_FEE_PER_SIDE,
                    "queue_sessions": QUEUE_SESSIONS if capacity_mode == "queue" else 0,
                    "intents": int(stats["intents"]),
                    "fills": int(stats["filled"]),
                    "queue_fills": int(stats["filled_after_queue"]),
                    "dropped_cash": int(stats["dropped_cash"]),
                    "dropped_unpriceable": int(stats["dropped_unpriceable"]),
                    "not_activated": int(stats["not_activated"]),
                    "captured_signal_share": captured_signal_share(
                        stats["filled"], stats["dropped_cash"]
                    ),
                    "ending_equity_eur": ending_equity,
                    "absolute_profit_eur": ending_equity - float(capital),
                    "total_return": ending_equity / float(capital) - 1.0,
                    "sharpe": risk["sharpe"],
                    "max_drawdown": risk["max_drawdown"],
                    "information_ratio": risk["information_ratio"],
                    "avg_open_positions": float(equity["open_positions"].mean()),
                    "max_open_positions": int(equity["open_positions"].max()),
                }
            )
    return pd.DataFrame(rows)


def run_sweep(
    intents: pd.DataFrame,
    price_lookup: dict,
    *,
    db_path: str,
) -> pd.DataFrame:
    """Load each year's SPY calendar and run the fixed capital grid."""
    frames: list[pd.DataFrame] = []
    for year, year_intents in intents.groupby("test_year", sort=True):
        start = pd.Timestamp(year_intents["entry_date"].min())
        end = pd.Timestamp(year_intents["entry_date"].max()) + pd.Timedelta(
            days=(HOLD + QUEUE_SESSIONS) * 2 + 30
        )
        spy = load_spy_prices(db_path, start, end)
        if spy.empty:
            raise ValueError(f"missing SPY prices for test year {int(year)}")
        frames.append(
            simulate_capital_grid_for_year(
                year_intents,
                price_lookup,
                spy,
                test_year=int(year),
            )
        )
    if not frames:
        raise ValueError("capital-scaling sweep produced no feasible years")
    return pd.concat(frames, ignore_index=True)


def summarize(
    cells: pd.DataFrame,
    *,
    full_year_max: int = FULL_YEAR_MAX,
) -> pd.DataFrame:
    """Aggregate full years and calculate adjacent-capital marginal profit."""
    full = cells[cells["test_year"] <= full_year_max]
    rows: list[dict[str, object]] = []
    for keys, group in full.groupby(
        ["capacity_mode", "capital_order", "capital_label", "capital_eur"],
        sort=False,
    ):
        capacity_mode, capital_order, capital_label, capital = keys
        fills = int(group["fills"].sum())
        drops = int(group["dropped_cash"].sum())
        rows.append(
            {
                "capacity_mode": capacity_mode,
                "capital_order": int(capital_order),
                "capital_label": capital_label,
                "capital_eur": float(capital),
                "years": int(group["test_year"].nunique()),
                "fills": fills,
                "queue_fills": int(group["queue_fills"].sum()),
                "dropped_cash": drops,
                "captured_signal_share": captured_signal_share(fills, drops),
                "mean_ending_equity_eur": float(group["ending_equity_eur"].mean()),
                "mean_absolute_profit_eur": float(group["absolute_profit_eur"].mean()),
                "mean_total_return": float(group["total_return"].mean()),
                "mean_sharpe": float(group["sharpe"].mean()),
                "mean_max_drawdown": float(group["max_drawdown"].mean()),
                "mean_information_ratio": float(group["information_ratio"].mean()),
                "mean_avg_open_positions": float(group["avg_open_positions"].mean()),
            }
        )
    summary = pd.DataFrame(rows).sort_values(
        ["capacity_mode", "capital_order"]
    ).reset_index(drop=True)
    summary["delta_capital_eur"] = np.nan
    summary["delta_mean_profit_eur"] = np.nan
    summary["marginal_alpha_per_eur"] = np.nan
    for _mode, indexes in summary.groupby("capacity_mode", sort=False).groups.items():
        idx = list(indexes)
        delta_capital = summary.loc[idx, "capital_eur"].diff()
        delta_profit = summary.loc[idx, "mean_absolute_profit_eur"].diff()
        summary.loc[idx, "delta_capital_eur"] = delta_capital.to_numpy()
        summary.loc[idx, "delta_mean_profit_eur"] = delta_profit.to_numpy()
        summary.loc[idx, "marginal_alpha_per_eur"] = (
            delta_profit / delta_capital
        ).to_numpy()

    baseline = summary[summary["capacity_mode"] == "baseline"].set_index(
        "capital_order"
    )
    summary["queue_capture_uplift_pp"] = summary.apply(
        lambda row: (
            row["captured_signal_share"]
            - baseline.loc[row["capital_order"], "captured_signal_share"]
        )
        * 100.0,
        axis=1,
    )
    summary["queue_profit_uplift_eur"] = summary.apply(
        lambda row: row["mean_absolute_profit_eur"]
        - baseline.loc[row["capital_order"], "mean_absolute_profit_eur"],
        axis=1,
    )
    return summary


def _fmt(value: object, *, pct: bool = False, eur: bool = False, digits: int = 2) -> str:
    if value is None or pd.isna(value):
        return ""
    number = float(value)
    if pct:
        return f"{number * 100:.{digits}f}%"
    if eur:
        return f"EUR {number:,.{digits}f}"
    return f"{number:.{digits}f}"


def _line_chart(
    summary: pd.DataFrame,
    *,
    metric: str,
    title: str,
    value_format,
) -> str:
    width, height = 900, 260
    left, right, top, bottom = 72, 24, 34, 54
    plot_w, plot_h = width - left - right, height - top - bottom
    values = pd.to_numeric(summary[metric], errors="coerce")
    finite = values[np.isfinite(values)]
    if finite.empty:
        return ""
    low = min(0.0, float(finite.min()))
    high = float(finite.max())
    if high <= low:
        high = low + 1.0
    labels = (
        summary.sort_values("capital_order")
        .drop_duplicates("capital_order")["capital_label"]
        .tolist()
    )
    x_by_order = {
        i: left + (plot_w * i / max(len(labels) - 1, 1)) for i in range(len(labels))
    }

    def y(value: float) -> float:
        return top + plot_h * (high - value) / (high - low)

    parts = [
        f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{html.escape(title)}">',
        f'<text x="{left}" y="20" font-size="15" font-weight="700">{html.escape(title)}</text>',
        f'<line x1="{left}" y1="{top + plot_h}" x2="{width-right}" y2="{top + plot_h}" stroke="#9aa8b6"/>',
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_h}" stroke="#9aa8b6"/>',
    ]
    for tick in np.linspace(low, high, 4):
        yy = y(float(tick))
        parts.append(
            f'<line x1="{left}" y1="{yy:.1f}" x2="{width-right}" y2="{yy:.1f}" stroke="#e4e9ef"/>'
        )
        parts.append(
            f'<text x="{left-8}" y="{yy+4:.1f}" text-anchor="end" font-size="11" fill="#596979">{html.escape(value_format(float(tick)))}</text>'
        )
    colors = {"baseline": "#176b58", "queue": "#3f6fa8"}
    for mode in CAPACITY_MODES:
        group = summary[summary["capacity_mode"] == mode].sort_values("capital_order")
        points = [
            (x_by_order[int(row.capital_order)], y(float(getattr(row, metric))))
            for row in group.itertuples(index=False)
            if np.isfinite(float(getattr(row, metric)))
        ]
        if not points:
            continue
        point_text = " ".join(f"{x:.1f},{yy:.1f}" for x, yy in points)
        parts.append(
            f'<polyline points="{point_text}" fill="none" stroke="{colors[mode]}" stroke-width="3"/>'
        )
        for x, yy in points:
            parts.append(
                f'<circle cx="{x:.1f}" cy="{yy:.1f}" r="4" fill="{colors[mode]}"/>'
            )
    for order, label in enumerate(labels):
        parts.append(
            f'<text x="{x_by_order[order]:.1f}" y="{height-24}" text-anchor="middle" font-size="11" fill="#425466">{html.escape(label)}</text>'
        )
    parts.extend(
        [
            f'<line x1="{width-205}" y1="18" x2="{width-178}" y2="18" stroke="#176b58" stroke-width="3"/><text x="{width-170}" y="22" font-size="11">baseline</text>',
            f'<line x1="{width-105}" y1="18" x2="{width-78}" y2="18" stroke="#3f6fa8" stroke-width="3"/><text x="{width-70}" y="22" font-size="11">queue</text>',
            "</svg>",
        ]
    )
    return "".join(parts)


def build_html(
    summary: pd.DataFrame,
    cells: pd.DataFrame,
    *,
    variant: str = "baseline",
    p90_notional: float = 250.0,
    p95_notional: float = 500.0,
    start_test_year: int = 2020,
    complete_through_year: int = FULL_YEAR_MAX,
) -> str:
    table_rows = "".join(
        "<tr>"
        f"<td>{html.escape(str(row.capacity_mode))}</td>"
        f"<td>{html.escape(str(row.capital_label))}</td>"
        f"<td class='num'>{int(row.fills)}</td>"
        f"<td class='num'>{int(row.dropped_cash)}</td>"
        f"<td class='num'>{_fmt(row.captured_signal_share, pct=True, digits=1)}</td>"
        f"<td class='num'>{_fmt(row.mean_absolute_profit_eur, eur=True)}</td>"
        f"<td class='num'>{_fmt(row.mean_total_return, pct=True)}</td>"
        f"<td class='num'>{_fmt(row.mean_sharpe)}</td>"
        f"<td class='num'>{_fmt(row.mean_max_drawdown, pct=True)}</td>"
        f"<td class='num'>{_fmt(row.mean_avg_open_positions, digits=1)}</td>"
        f"<td class='num'>{_fmt(row.marginal_alpha_per_eur, digits=4)}</td>"
        "</tr>"
        for row in summary.itertuples(index=False)
    )
    threshold_text = []
    for mode in CAPACITY_MODES:
        eligible = summary[
            (summary["capacity_mode"] == mode)
            & (summary["captured_signal_share"] > 0.90)
        ].sort_values("capital_order")
        label = eligible.iloc[0]["capital_label"] if not eligible.empty else "not reached"
        threshold_text.append(f"<b>{mode}</b>: {html.escape(str(label))}")
    captured_chart = _line_chart(
        summary,
        metric="captured_signal_share",
        title="Captured-signal share versus capital",
        value_format=lambda value: f"{value * 100:.0f}%",
    )
    profit_chart = _line_chart(
        summary,
        metric="mean_absolute_profit_eur",
        title="Mean absolute portfolio profit versus capital",
        value_format=lambda value: f"EUR {value:,.0f}",
    )
    marginal_chart = _line_chart(
        summary,
        metric="marginal_alpha_per_eur",
        title="Marginal profit per additional EUR of capital",
        value_format=lambda value: f"{value:.3f}",
    )
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Capital-scaling diagnostic</title>
<style>
:root{{--bg:#f4f6f9;--paper:#fff;--ink:#16212b;--muted:#5b6b7b;--line:#dce3ec;--head:#e9eef5;--warn:#fff4d8;--warnline:#c69b2d}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--ink);font-family:"Segoe UI",Arial,sans-serif;line-height:1.5}}
main{{max-width:1180px;margin:0 auto;padding:34px 22px 64px}}h1{{font-size:25px;margin:0 0 4px}}h2{{font-size:18px;margin:28px 0 8px}}p{{max-width:1020px;color:#33414f}}.sub{{color:var(--muted);margin-top:0}}
.charts{{display:grid;grid-template-columns:1fr;gap:12px}}.chart{{background:var(--paper);border:1px solid var(--line);padding:8px}}svg{{width:100%;height:auto;display:block}}
table{{width:100%;border-collapse:collapse;background:var(--paper);border:1px solid var(--line);font-size:12.5px;margin:12px 0;overflow:auto}}
th,td{{padding:7px 8px;border-bottom:1px solid var(--line);text-align:left;white-space:nowrap}}th{{background:var(--head);font-size:11.5px}}td.num,th.num{{text-align:right;font-variant-numeric:tabular-nums}}
.note{{background:var(--warn);border:1px solid var(--warnline);border-left:5px solid var(--warnline);padding:12px 16px;margin:16px 0}}code{{background:#edf1f6;padding:1px 5px;border-radius:4px}}
</style></head><body><main>
<h1>Capital-scaling diagnostic</h1>
<p class="sub">Fixed {html.escape(variant)} GNB picks &middot; fixed EUR {p90_notional:,.0f}/{p95_notional:,.0f} tickets &middot; 20-session hold &middot; 5 bps + EUR 1 per side &middot; baseline and five-session queue</p>
<div class="note"><b>Interpretation trap:</b> with ticket sizes fixed, percentage return mechanically approaches zero as capital grows because more cash remains idle. Volatility is diluted too; Sharpe may stay similar or move because of timing and compounding, but any decline is not evidence that signal alpha disappeared. Capacity is read from captured-signal share, absolute EUR profit, and marginal profit per extra EUR.</div>
<p>The first capital with captured share above 90% is {'; '.join(threshold_text)}. “Unbounded” is operationally EUR 1 billion, used only to reveal the all-priceable-intent ceiling.</p>
<div class="charts"><div class="chart">{captured_chart}</div><div class="chart">{profit_chart}</div><div class="chart">{marginal_chart}</div></div>
<h2>Full-year summary ({start_test_year}&ndash;{complete_through_year})</h2>
<table><thead><tr><th>Capacity mode</th><th>Capital</th><th class="num">Fills</th><th class="num">Cash drops</th><th class="num">Captured</th><th class="num">Mean profit</th><th class="num">Mean return</th><th class="num">Sharpe</th><th class="num">Mean max DD</th><th class="num">Avg open</th><th class="num">Marginal/EUR</th></tr></thead><tbody>{table_rows}</tbody></table>
<h2>How to read the curves</h2>
<p><b>Captured-signal share</b> is fills / (fills + cash drops); unpriceable signals are excluded. Its flattening shows when extra capital no longer rescues orders. <b>Absolute profit</b> is ending equity minus starting capital after the fixed fees; its flattening is the practical capacity ceiling under frozen ticket sizes. <b>Marginal/EUR</b> is the change in mean absolute profit divided by the adjacent increase in capital. It is descriptive portfolio profit per added euro, not a formal asset-pricing alpha estimate.</p>
<p>The queue arm retries cash-blocked orders for five stock sessions at actual later closes. Its value should shrink toward zero as capital removes the original cash constraint. Queue and baseline can realize different returns because delayed fills use different prices and exits.</p>
<div class="note"><b>Caveats:</b> fixed tickets deliberately leave capital idle; overlapping trades and model search are not included in an uncertainty estimate; this is descriptive capacity accounting.</div>
<p class="sub">Rows: {len(cells)} cell-years. Source: <code>ml/capital_scaling_diagnostic.py</code>. Data: <code>capital_scaling_cells.csv</code> and <code>capital_scaling_summary.csv</code>.</p>
</main></body></html>"""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Pre-registered frozen-pick capital-scaling diagnostic."
    )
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
    parser.add_argument("--p90-notional", type=float, default=250.0)
    parser.add_argument("--p95-notional", type=float, default=500.0)
    parser.add_argument(
        "--output-dir",
        default="generated_results/capital_scaling",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    output_dir = Path(args.output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise SystemExit(
            f"refusing to overwrite non-empty result directory: {output_dir}"
        )
    output_dir.mkdir(parents=True, exist_ok=True)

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
    selected = select_traded(
        events,
        start_test_year=args.start_test_year,
        end_test_year=args.end_test_year,
        top_tickers=args.top_tickers,
        top_names=args.top_names,
        variant=args.variant,
    )
    intents = build_intents(
        selected,
        p90_notional=args.p90_notional,
        p95_notional=args.p95_notional,
    )

    start_date = pd.Timestamp(selected["entry_date"].min())
    end_date = pd.Timestamp(selected["entry_date"].max()) + pd.Timedelta(
        days=(HOLD + QUEUE_SESSIONS) * 2 + 45
    )
    historical_tickers = sorted(
        selected[selected["row_source"].ne("live_pipeline")]["ticker_normalized"]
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

    cells = run_sweep(intents, price_lookup, db_path=args.db_path)
    summary = summarize(cells, full_year_max=args.complete_through_year)
    cells.to_csv(output_dir / "capital_scaling_cells.csv", index=False)
    summary.to_csv(output_dir / "capital_scaling_summary.csv", index=False)
    (output_dir / "capital_scaling.html").write_text(
        build_html(
            summary,
            cells,
            variant=args.variant,
            p90_notional=args.p90_notional,
            p95_notional=args.p95_notional,
            start_test_year=args.start_test_year,
            complete_through_year=args.complete_through_year,
        ),
        encoding="utf-8",
    )
    write_run_stamp(
        output_dir / "run_config.json",
        run_stamp(
            tables={
                "historical": args.historical_table,
                "live": args.live_table,
                "vix": args.vix_table,
            },
            db_path=args.db_path,
            extra={
                "analysis": "capital scaling diagnostic",
                "variant": args.variant,
                "active_feature_variant": args.active_feature_variant,
                "start_test_year": args.start_test_year,
                "end_test_year": args.end_test_year,
                "complete_through_year": args.complete_through_year,
                "p90_notional": args.p90_notional,
                "p95_notional": args.p95_notional,
                "capital_grid": [list(row) for row in CAPITAL_GRID],
                "cost_bps": COST_BPS,
                "flat_fee_per_side_eur": FLAT_FEE_PER_SIDE,
            },
        ),
    )
    print(
        json.dumps(
            {
                "status": "retrospective descriptive accounting",
                "selected_signals": int(len(intents)),
                "cell_years": int(len(cells)),
                "full_year_summary": summary.round(6).to_dict("records"),
                "output_dir": str(output_dir),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
