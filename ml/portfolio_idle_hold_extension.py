"""Compare a fixed hold with a queue aware idle hold extension.

Canonical inputs:

* historical: ``ml_baseline_events_spycandidate``
* live: ``ml_live_events_spyclean``
* VIX: ``market_vix_daily_cboe``
* active feature variant: ``exact_trade_size_sector_unknown``

For test year Y, the requested Gaussian Naive Bayes variant is fitted through
Y minus 2.
The q90 and q95 score thresholds come from Y minus 1, and Y is evaluated once.
Every arm starts with EUR 12,000 and uses EUR 500 for q90 to q95 signals and
EUR 1,000 for q95 plus signals. Entries use the next stock close and costs are
zero.

The comparison contains:

* fixed twenty sessions with immediate cash drops, the current headline rule;
* fixed twenty sessions with a five session retry queue;
* the same retry queue plus the proposed idle extension.

The proposed rule reviews each position at sessions 20, 25, 30, 35, 40, and
45. It extends by five stock sessions only when no fresh or retried qualifying
signal is ready that day. It sells at the checkpoint when an order is waiting
and always sells by session 50. Sales happen before purchases at that close.

This is a retrospective development diagnostic over 2020 to 2026. It does not
change the current portfolio default or provide untouched holdout evidence.
If the stored Stooq SPY series ends before the last possible stock exit, the
optional ``--extend-spy`` flag fetches later Yahoo observations in memory. It
accepts them only after at least five overlap closes match the stored series
within 0.5 percent. It does not change the database.
"""

from __future__ import annotations

import argparse
import html
import json
from datetime import date, datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from compare_gnb_xgboost_portfolio_sizing import CALENDAR_SLACK_DAYS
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
    spy_monthly_dca_return,
    spy_trade_matched_return,
)
from portfolio_cost_capacity_sweep import build_intents
from congress_ptr.prices import YahooFinanceProvider
from traded_score_spike_analysis import select_traded


MODEL = "gaussian_nb_log1p"


def model_name_for_variant(variant: str) -> str:
    if variant == "baseline":
        return "gaussian_nb"
    if variant == "log1p":
        return "gaussian_nb_log1p"
    raise ValueError(f"unsupported GNB variant: {variant}")


CAPITAL = 12_000.0
Q90_NOTIONAL = 500.0
Q95_NOTIONAL = 1_000.0
BASE_HOLD = 20
EXTENSION_STEP = 5
MAX_HOLD = 50
QUEUE_SESSIONS = 5
ARMS = (
    {
        "arm": "fixed_20_cash_drop",
        "label": "Fixed 20, cash drop",
        "capacity_mode": "baseline",
        "extension": 0,
        "max_hold": None,
    },
    {
        "arm": "fixed_20_queue_5",
        "label": "Fixed 20, queue 5",
        "capacity_mode": "queue",
        "extension": 0,
        "max_hold": None,
    },
    {
        "arm": "idle_extend_20_to_50_queue_5",
        "label": "Idle extension, 20 to 50",
        "capacity_mode": "queue",
        "extension": EXTENSION_STEP,
        "max_hold": MAX_HOLD,
    },
)


def required_calendar_end(
    intents: pd.DataFrame,
    price_lookup: dict[tuple[str, object], pd.Series],
) -> pd.Timestamp:
    """Return the latest possible queued entry plus maximum hold date."""
    end_dates: list[pd.Timestamp] = []
    maximum_index = QUEUE_SESSIONS + MAX_HOLD
    for row in intents.itertuples(index=False):
        series = price_lookup.get(row.price_key)
        if series is None:
            continue
        future = series[series.index > pd.Timestamp(row.entry_date)]
        if len(future) <= BASE_HOLD:
            continue
        end_dates.append(
            pd.Timestamp(future.index[min(maximum_index, len(future) - 1)])
        )
    if not end_dates:
        raise ValueError("no priceable intents available for calendar end")
    return max(end_dates)


def spy_calendar_through_exit(
    spy: pd.Series,
    required_exit_date: pd.Timestamp,
) -> pd.Series:
    """Keep SPY sessions through the first close on or after the last exit."""
    if spy.empty:
        raise ValueError("missing SPY calendar")
    eligible_end = spy.index[spy.index >= pd.Timestamp(required_exit_date)]
    if eligible_end.empty:
        raise ValueError(
            "SPY price history ends before the latest possible stock exit"
        )
    return spy.loc[: eligible_end[0]]


def merge_spy_extension(
    existing: pd.Series,
    fetched: pd.Series,
    *,
    required_exit_date: pd.Timestamp,
    provider: str = "stooq",
    tolerance: float = 0.005,
) -> tuple[pd.Series, dict[str, object]]:
    """Validate and merge an in-memory SPY extension from the same provider."""
    if existing.empty or fetched.empty:
        raise ValueError("SPY extension requires existing and fetched prices")
    existing = existing.copy().sort_index().astype(float)
    fetched = fetched.copy().sort_index().astype(float)
    if (
        not np.isfinite(fetched.to_numpy()).all()
        or (fetched.to_numpy() <= 0).any()
    ):
        raise ValueError("fetched SPY extension contains invalid closes")
    common = existing.index.intersection(fetched.index)
    if len(common) < 5:
        raise ValueError("SPY extension has fewer than five overlap sessions")
    relative = (
        (existing.loc[common] - fetched.loc[common]).abs()
        / existing.loc[common].abs()
    )
    max_relative_difference = float(relative.max())
    if max_relative_difference > tolerance:
        raise ValueError(
            "SPY extension fails the existing-close convention check"
        )
    new_rows = fetched.loc[~fetched.index.isin(existing.index)]
    combined = pd.concat([existing, new_rows]).sort_index()
    spy_calendar_through_exit(combined, required_exit_date)
    return combined, {
        "provider": provider,
        "overlap_sessions": int(len(common)),
        "max_overlap_relative_difference": max_relative_difference,
        "new_rows_in_memory": int(len(new_rows)),
        "local_max_date": existing.index.max().strftime("%Y-%m-%d"),
        "extended_max_date": combined.index.max().strftime("%Y-%m-%d"),
    }


def fetch_spy_extension(
    existing: pd.Series,
    *,
    required_exit_date: pd.Timestamp,
    timeout: int = 45,
    max_retries: int = 3,
) -> tuple[pd.Series, dict[str, object]]:
    """Fetch a validated SPY extension without writing to the database."""
    required = pd.Timestamp(required_exit_date)
    today = pd.Timestamp(date.today())
    if required > today:
        raise ValueError(
            "latest possible stock exit is in the future; SPY cannot be extended"
        )
    fetch_start = existing.index.max() - pd.Timedelta(days=30)
    yahoo = YahooFinanceProvider(timeout=timeout, max_retries=max_retries)
    bars = yahoo.fetch_prices_daily(
        "SPY",
        fetch_start.date(),
        (today + pd.Timedelta(days=1)).date(),
    )
    fetched = pd.Series(
        {
            pd.Timestamp(bar.date): float(bar.close)
            for bar in bars
            if bar.close is not None
        },
        dtype=float,
    ).sort_index()
    if fetched.empty:
        raise ValueError("Yahoo SPY extension fetch returned no rows")
    return merge_spy_extension(
        existing,
        fetched,
        required_exit_date=required,
        provider="yahoo",
    )


def build_experiment_intents(selected: pd.DataFrame) -> pd.DataFrame:
    """Build the fixed EUR 500 and EUR 1,000 intent set."""
    intents = build_intents(
        selected,
        p90_notional=Q90_NOTIONAL,
        p95_notional=Q95_NOTIONAL,
    ).reset_index(drop=True)
    intents["intent_id"] = np.arange(len(intents), dtype=int)
    intents["notional"] = np.where(
        selected["band"].to_numpy() == "q95_plus",
        Q95_NOTIONAL,
        Q90_NOTIONAL,
    )
    return intents


def _hold_statistics(fills: list[dict[str, object]]) -> dict[str, float | int]:
    holds = np.asarray(
        [float(fill.get("actual_hold_sessions", BASE_HOLD)) for fill in fills],
        dtype=float,
    )
    if holds.size == 0:
        return {
            "mean_actual_hold_sessions": float("nan"),
            "median_actual_hold_sessions": float("nan"),
            "extended_fills": 0,
            "extended_fill_share": float("nan"),
        }
    return {
        "mean_actual_hold_sessions": float(holds.mean()),
        "median_actual_hold_sessions": float(np.median(holds)),
        "extended_fills": int((holds > BASE_HOLD).sum()),
        "extended_fill_share": float((holds > BASE_HOLD).mean()),
    }


def run_year_arms(
    intents: pd.DataFrame,
    price_lookup: dict[tuple[str, object], pd.Series],
    calendar: pd.DatetimeIndex,
    spy: pd.Series,
    *,
    test_year: int,
    capital: float,
    spy_dca_return: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run all fixed and dynamic arms on one selected annual intent set."""
    rows: list[dict[str, object]] = []
    equity_parts: list[pd.DataFrame] = []
    for config in ARMS:
        equity, stats, fills = simulate_orders_with_capacity(
            intents,
            price_lookup,
            calendar,
            capital=capital,
            hold_days=BASE_HOLD,
            cost_bps=0.0,
            flat_fee=0.0,
            capacity_mode=str(config["capacity_mode"]),
            queue_sessions=QUEUE_SESSIONS,
            idle_hold_extension_sessions=int(config["extension"]),
            idle_hold_max_sessions=config["max_hold"],
        )
        if equity.empty:
            raise ValueError(f"{test_year} {config['arm']}: empty equity path")
        total_return = float(equity["equity"].iloc[-1] / capital - 1.0)
        risk = compute_risk_metrics(equity, benchmark_prices=spy)
        matched_return, matched_orders = spy_trade_matched_return(
            spy=spy,
            filled_orders=fills,
            capital=capital,
        )
        filled = int(stats["filled"])
        dropped = int(stats["dropped_cash"])
        rows.append(
            {
                "test_year": int(test_year),
                "model": MODEL,
                "arm": config["arm"],
                "arm_label": config["label"],
                "signals": int(len(intents)),
                "fills": filled,
                "cash_drops": dropped,
                "queue_fills": int(stats["filled_after_queue"]),
                "captured_signal_share": (
                    filled / (filled + dropped)
                    if filled + dropped
                    else float("nan")
                ),
                "hold_extensions": int(stats["hold_extensions"]),
                "exits_for_waiting_orders": int(
                    stats["exits_for_waiting_orders"]
                ),
                "exits_at_max_hold": int(stats["exits_at_max_hold"]),
                **_hold_statistics(fills),
                "profit_eur": total_return * capital,
                "portfolio_return": total_return,
                "spy_monthly_dca_return": float(spy_dca_return),
                "excess_vs_monthly_spy": total_return - spy_dca_return,
                "spy_trade_matched_return": matched_return,
                "excess_vs_trade_matched_spy": total_return - matched_return,
                "spy_trade_matched_orders": int(matched_orders),
                "sharpe": risk["sharpe"],
                "information_ratio": risk["information_ratio"],
                "max_drawdown": risk["max_drawdown"],
                "avg_open_positions": float(equity["open_positions"].mean()),
                "ending_open_positions": int(
                    equity["open_positions"].iloc[-1]
                ),
            }
        )
        arm_equity = equity.copy()
        arm_equity["test_year"] = int(test_year)
        arm_equity["arm"] = config["arm"]
        equity_parts.append(arm_equity)
    return pd.DataFrame(rows), pd.concat(equity_parts, ignore_index=True)


def summarize(yearly: pd.DataFrame, *, complete_through_year: int) -> pd.DataFrame:
    """Summarize complete annual portfolio observations by arm."""
    complete = yearly[yearly["test_year"].le(complete_through_year)]
    return (
        complete.groupby(["arm", "arm_label"], as_index=False)
        .agg(
            years=("test_year", "nunique"),
            signals=("signals", "sum"),
            fills=("fills", "sum"),
            cash_drops=("cash_drops", "sum"),
            queue_fills=("queue_fills", "sum"),
            mean_captured_signal_share=("captured_signal_share", "mean"),
            mean_actual_hold_sessions=("mean_actual_hold_sessions", "mean"),
            mean_extended_fill_share=("extended_fill_share", "mean"),
            hold_extensions=("hold_extensions", "sum"),
            exits_for_waiting_orders=("exits_for_waiting_orders", "sum"),
            exits_at_max_hold=("exits_at_max_hold", "sum"),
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
            mean_information_ratio=("information_ratio", "mean"),
            worst_drawdown=("max_drawdown", "min"),
            mean_open_positions=("avg_open_positions", "mean"),
            ending_open_positions=("ending_open_positions", "sum"),
        )
        .sort_values("arm")
        .reset_index(drop=True)
    )


def paired_dynamic_effect(
    yearly: pd.DataFrame, *, complete_through_year: int
) -> pd.DataFrame:
    """Return dynamic minus fixed queue changes for each complete year."""
    metrics = [
        "portfolio_return",
        "excess_vs_monthly_spy",
        "sharpe",
        "max_drawdown",
        "fills",
        "cash_drops",
        "captured_signal_share",
        "mean_actual_hold_sessions",
    ]
    complete = yearly[yearly["test_year"].le(complete_through_year)]
    control = complete[complete["arm"].eq("fixed_20_queue_5")][
        ["test_year", *metrics]
    ]
    dynamic = complete[
        complete["arm"].eq("idle_extend_20_to_50_queue_5")
    ][["test_year", *metrics]]
    merged = control.merge(
        dynamic,
        on="test_year",
        suffixes=("_fixed_queue", "_dynamic"),
        validate="one_to_one",
    )
    for metric in metrics:
        merged[f"delta_{metric}"] = (
            merged[f"{metric}_dynamic"] - merged[f"{metric}_fixed_queue"]
        )
    return merged.sort_values("test_year").reset_index(drop=True)


def _format_table(frame: pd.DataFrame) -> str:
    display = frame.copy()
    for column in display:
        if any(
            token in column
            for token in (
                "return",
                "excess",
                "drawdown",
                "share",
            )
        ):
            display[column] = display[column].map(
                lambda value: "" if pd.isna(value) else f"{value:.2%}"
            )
        elif "profit_eur" in column:
            display[column] = display[column].map(
                lambda value: "" if pd.isna(value) else f"{value:,.2f}"
            )
        elif any(
            token in column
            for token in ("sharpe", "information_ratio", "open_positions")
        ):
            display[column] = display[column].map(
                lambda value: "" if pd.isna(value) else f"{value:.3f}"
            )
    return display.to_html(index=False, border=0, escape=True)


def render_svg(yearly: pd.DataFrame, *, complete_through_year: int) -> str:
    """Render annual excess and realized holding period as one SVG."""
    complete = yearly[yearly["test_year"].le(complete_through_year)].copy()
    years = sorted(complete["test_year"].astype(int).unique())
    width, height = 1200, 650
    left, right = 105, 40
    top_a, height_a = 75, 300
    top_b, height_b = 455, 125
    plot_width = width - left - right
    colors = {
        "fixed_20_cash_drop": "#6f7f90",
        "fixed_20_queue_5": "#3572a5",
        "idle_extend_20_to_50_queue_5": "#16745b",
    }
    labels = {str(row["arm"]): str(row["label"]) for row in ARMS}
    values = complete["excess_vs_monthly_spy"].to_numpy(dtype=float)
    low = min(float(values.min()), 0.0)
    high = max(float(values.max()), 0.0)
    pad = max((high - low) * 0.12, 0.02)
    low -= pad
    high += pad

    def x(year: int) -> float:
        if len(years) == 1:
            return left + plot_width / 2
        return left + years.index(year) * plot_width / (len(years) - 1)

    def y(value: float) -> float:
        return top_a + (high - value) / (high - low) * height_a

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
        f'height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="40" y="34" font-family="Arial" font-size="22" '
        'font-weight="700" fill="#10233f">Queue aware holding rule</text>',
        '<text x="40" y="57" font-family="Arial" font-size="13" '
        'fill="#5b6b7b">Annual excess versus monthly SPY and realized holding period</text>',
    ]
    for tick in np.linspace(low, high, 6):
        yy = y(float(tick))
        parts.append(
            f'<line x1="{left}" y1="{yy:.1f}" x2="{width-right}" '
            f'y2="{yy:.1f}" stroke="#dce3ea" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{left-12}" y="{yy+4:.1f}" text-anchor="end" '
            f'font-family="Arial" font-size="11" fill="#5b6b7b">{tick:.0%}</text>'
        )
    for index, arm in enumerate(colors):
        group = complete[complete["arm"].eq(arm)].sort_values("test_year")
        points = " ".join(
            f"{x(int(row.test_year)):.1f},{y(float(row.excess_vs_monthly_spy)):.1f}"
            for row in group.itertuples(index=False)
        )
        parts.append(
            f'<polyline points="{points}" fill="none" stroke="{colors[arm]}" '
            'stroke-width="3"/>'
        )
        for row in group.itertuples(index=False):
            parts.append(
                f'<circle cx="{x(int(row.test_year)):.1f}" '
                f'cy="{y(float(row.excess_vs_monthly_spy)):.1f}" r="5" '
                f'fill="{colors[arm]}"/>'
            )
        legend_x = 620 + index * 185
        parts.append(
            f'<line x1="{legend_x}" y1="35" x2="{legend_x+24}" y2="35" '
            f'stroke="{colors[arm]}" stroke-width="4"/>'
        )
        parts.append(
            f'<text x="{legend_x+31}" y="39" font-family="Arial" '
            f'font-size="11" fill="#24384d">{html.escape(labels[arm])}</text>'
        )
    for year in years:
        parts.append(
            f'<text x="{x(year):.1f}" y="{top_a+height_a+24}" '
            f'text-anchor="middle" font-family="Arial" font-size="12" '
            f'fill="#24384d">{year}</text>'
        )
    parts.append(
        f'<line x1="{left}" y1="{y(0):.1f}" x2="{width-right}" '
        f'y2="{y(0):.1f}" stroke="#24384d" stroke-width="1.5"/>'
    )

    summary = (
        complete.groupby(["arm", "arm_label"], as_index=False)[
            "mean_actual_hold_sessions"
        ]
        .mean()
        .sort_values("arm")
    )
    bar_width = 190
    gap = 80
    start_x = left + 90
    for index, row in enumerate(summary.itertuples(index=False)):
        value = float(row.mean_actual_hold_sessions)
        bar_height = value / MAX_HOLD * height_b
        xx = start_x + index * (bar_width + gap)
        yy = top_b + height_b - bar_height
        parts.append(
            f'<rect x="{xx}" y="{yy:.1f}" width="{bar_width}" '
            f'height="{bar_height:.1f}" rx="3" fill="{colors[row.arm]}"/>'
        )
        parts.append(
            f'<text x="{xx+bar_width/2:.1f}" y="{yy-8:.1f}" '
            f'text-anchor="middle" font-family="Arial" font-size="13" '
            f'font-weight="700" fill="#10233f">{value:.1f} sessions</text>'
        )
        parts.append(
            f'<text x="{xx+bar_width/2:.1f}" y="{top_b+height_b+23}" '
            f'text-anchor="middle" font-family="Arial" font-size="11" '
            f'fill="#24384d">{html.escape(row.arm_label)}</text>'
        )
    parts.append(
        f'<text x="40" y="{top_b-18}" font-family="Arial" font-size="16" '
        'font-weight="700" fill="#10233f">Mean realized holding sessions</text>'
    )
    parts.append("</svg>")
    return "\n".join(parts)


def render_html(
    yearly: pd.DataFrame,
    summary: pd.DataFrame,
    paired: pd.DataFrame,
    *,
    gnb_variant: str = "baseline",
) -> str:
    """Return the plain language result page."""
    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    summary_columns = [
        "arm_label",
        "years",
        "fills",
        "cash_drops",
        "queue_fills",
        "mean_captured_signal_share",
        "mean_actual_hold_sessions",
        "mean_return",
        "mean_spy",
        "mean_excess",
        "positive_excess_years",
        "mean_sharpe",
        "worst_drawdown",
        "ending_open_positions",
    ]
    yearly_columns = [
        "test_year",
        "arm_label",
        "signals",
        "fills",
        "cash_drops",
        "queue_fills",
        "captured_signal_share",
        "mean_actual_hold_sessions",
        "extended_fill_share",
        "portfolio_return",
        "spy_monthly_dca_return",
        "excess_vs_monthly_spy",
        "sharpe",
        "max_drawdown",
        "ending_open_positions",
    ]
    paired_columns = [
        "test_year",
        "delta_portfolio_return",
        "delta_excess_vs_monthly_spy",
        "delta_sharpe",
        "delta_max_drawdown",
        "delta_fills",
        "delta_cash_drops",
        "delta_captured_signal_share",
        "delta_mean_actual_hold_sessions",
    ]
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>Queue aware holding rule</title>
<style>
body{{font-family:Arial,sans-serif;background:#f4f6f8;color:#10233f;margin:0}}
main{{max-width:1500px;margin:auto;padding:30px}} section{{background:#fff;
border:1px solid #d7e0e8;padding:20px;margin:18px 0}} p,li{{line-height:1.5}}
.note{{border-left:5px solid #16745b;background:#eaf6f1;padding:13px 17px}}
.warn{{border-left-color:#b66b00;background:#fff4df}} table{{width:100%;
border-collapse:collapse;font-size:12px}} th{{background:#e8edf3}} th,td{{
padding:7px;border-bottom:1px solid #d8e0e8;text-align:right}}
th:first-child,td:first-child{{text-align:left}} img{{width:100%;height:auto}}
@media(max-width:900px){{main{{padding:14px;overflow-x:auto}}}}
</style></head><body><main>
<h1>Does idle time justify holding a stock longer?</h1>
<p>Generated {html.escape(generated)}. Complete years 2020 to 2025 are
summarized. Partial 2026 appears only in the annual output.</p>
<div class="note"><b>Rule:</b> review each position after twenty sessions. If
no qualifying order is ready that day, hold five more stock sessions. Repeat
the question every five sessions. Sell when an order is waiting, or after
fifty sessions at the latest.</div>
<section><h2>Comparison graph</h2>
<img src="idle_hold_extension.svg"
alt="Annual portfolio excess and realized holding periods">
<p>The fair test of the holding rule is the fixed queue arm against the idle
extension arm. Both use the same five session retry queue. The cash drop arm
shows the current headline protocol as context.</p></section>
<section><h2>Complete year summary</h2>
{_format_table(summary[summary_columns])}</section>
<section><h2>Dynamic rule minus fixed queue</h2>
{_format_table(paired[paired_columns])}
<p>A positive return difference means the dynamic exit earned more in that
year. A larger actual holding period confirms that the rule was used.</p>
</section>
<section><h2>Every year</h2>
{_format_table(yearly[yearly_columns])}</section>
<section><h2>What changes and what stays fixed</h2>
<ul>
<li>The canonical 17,491 row data, official Cboe VIX, {html.escape(gnb_variant)} GNB scores, prior
year thresholds, selected signals, ticket amounts, capital, and entry rule
stay fixed.</li>
<li>The fair control and candidate both retry an unaffordable order for five
sessions.</li>
<li>Only the candidate can extend an existing position beyond twenty
sessions.</li>
</ul></section>
<div class="note warn"><b>Limits:</b> the rule was proposed after earlier
holding period results were observed. The years 2020 to 2026 are development
years. A new result is descriptive and cannot establish that this rule will
work in future data. Longer holds also use the old twenty session model score.
Costs, taxes, foreign exchange, liquidity, and market impact are excluded.</div>
</main></body></html>"""


def main(argv: list[str] | None = None) -> None:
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
    parser.add_argument("--complete-through-year", type=int, default=2025)
    parser.add_argument("--top-tickers", type=int, default=100)
    parser.add_argument("--top-names", type=int, default=50)
    parser.add_argument("--capital", type=float, default=CAPITAL)
    parser.add_argument(
        "--gnb-variant",
        required=True,
        choices=("baseline", "log1p"),
        help="Model matrix to test. The archived thesis sensitivity used log1p; choose explicitly.",
    )
    parser.add_argument(
        "--extend-spy",
        dest="extend_spy",
        action="store_true",
        help=(
            "when local SPY ends too early, fetch and validate an extension "
            "in memory without changing the database"
        ),
    )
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
    selected = select_traded(
        events,
        start_test_year=args.start_test_year,
        end_test_year=args.end_test_year,
        top_tickers=args.top_tickers,
        top_names=args.top_names,
        variant=args.gnb_variant,
    )
    intents = build_experiment_intents(selected)

    start_date = pd.Timestamp(selected["entry_date"].min())
    end_date = pd.Timestamp(selected["entry_date"].max()) + pd.Timedelta(
        days=CALENDAR_SLACK_DAYS + MAX_HOLD * 2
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
    required_end_by_year = {
        int(year): required_calendar_end(year_intents, price_lookup)
        for year, year_intents in intents.groupby("test_year", sort=True)
    }
    latest_required_end = max(required_end_by_year.values())
    spy_all = load_spy_prices(
        args.db_path,
        intents["entry_date"].min(),
        pd.Timestamp(year=2100, month=1, day=1),
    )
    spy_extension = {
        "provider": "local prices_daily",
        "new_rows_in_memory": 0,
        "local_max_date": (
            spy_all.index.max().strftime("%Y-%m-%d") if not spy_all.empty else None
        ),
        "extended_max_date": (
            spy_all.index.max().strftime("%Y-%m-%d") if not spy_all.empty else None
        ),
    }
    if spy_all.empty:
        raise ValueError(
            "local SPY price history is empty; a validated extension requires "
            "stored overlap observations"
        )
    if spy_all.index.max() < latest_required_end:
        if not args.extend_spy:
            raise ValueError(
                "local SPY price history ends before the latest possible stock "
                "exit; rerun with --extend-spy"
            )
        spy_all, spy_extension = fetch_spy_extension(
            spy_all,
            required_exit_date=latest_required_end,
        )

    yearly_parts: list[pd.DataFrame] = []
    equity_parts: list[pd.DataFrame] = []
    for year, year_intents in intents.groupby("test_year", sort=True):
        start = year_intents["entry_date"].min()
        required_end = required_end_by_year[int(year)]
        # Load all SPY observations available after the year's first signal,
        # then stop at the first real SPY close that can process the last
        # possible stock exit. No fixed calendar-day buffer is assumed.
        spy = spy_calendar_through_exit(
            spy_all[spy_all.index >= start],
            required_end,
        )
        spy_year = spy_all[
            (spy_all.index >= pd.Timestamp(year=int(year), month=1, day=1))
            & (spy_all.index <= pd.Timestamp(year=int(year), month=12, day=31))
        ]
        spy_dca = spy_monthly_dca_return(spy_year, capital=args.capital)
        annual, equity = run_year_arms(
            year_intents,
            price_lookup,
            spy.index,
            spy,
            test_year=int(year),
            capital=args.capital,
            spy_dca_return=spy_dca,
        )
        yearly_parts.append(annual)
        equity_parts.append(equity)
        if (
            int(year) <= args.complete_through_year
            and annual["ending_open_positions"].ne(0).any()
        ):
            raise ValueError(
                f"{year}: complete-year simulation ended with open positions"
            )
        print(f"[portfolio] completed {int(year)}", flush=True)

    yearly = pd.concat(yearly_parts, ignore_index=True)
    equity = pd.concat(equity_parts, ignore_index=True)
    summary = summarize(
        yearly,
        complete_through_year=args.complete_through_year,
    )
    paired = paired_dynamic_effect(
        yearly,
        complete_through_year=args.complete_through_year,
    )
    yearly.to_csv(args.output_dir / "idle_hold_yearly.csv", index=False)
    summary.to_csv(args.output_dir / "idle_hold_summary.csv", index=False)
    paired.to_csv(args.output_dir / "idle_hold_paired.csv", index=False)
    equity.to_csv(args.output_dir / "idle_hold_equity.csv", index=False)
    (args.output_dir / "idle_hold_extension.svg").write_text(
        render_svg(
            yearly,
            complete_through_year=args.complete_through_year,
        ),
        encoding="utf-8",
    )
    (args.output_dir / "idle_hold_extension.html").write_text(
        render_html(
            yearly,
            summary,
            paired,
            gnb_variant=args.gnb_variant,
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
                "analysis": "queue aware idle hold extension",
                "active_feature_variant": args.active_feature_variant,
                "model": model_name_for_variant(args.gnb_variant),
                "gnb_variant": args.gnb_variant,
                "fit_rule": "train through Y-2; thresholds Y-1; test Y once",
                "capital": args.capital,
                "q90_notional": Q90_NOTIONAL,
                "q95_notional": Q95_NOTIONAL,
                "base_hold_sessions": BASE_HOLD,
                "extension_step_sessions": EXTENSION_STEP,
                "maximum_hold_sessions": MAX_HOLD,
                "queue_sessions": QUEUE_SESSIONS,
                "spy_calendar": spy_extension,
                "costs": 0.0,
                "complete_through_year": args.complete_through_year,
                "arms": [dict(config) for config in ARMS],
                "warning": "retrospective development-year diagnostic",
            },
        ),
    )
    print(
        json.dumps(
            {
                "output_dir": str(args.output_dir),
                "summary": summary.to_dict("records"),
                "mean_dynamic_minus_fixed_queue": {
                    column: float(paired[column].mean())
                    for column in paired
                    if column.startswith("delta_")
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
