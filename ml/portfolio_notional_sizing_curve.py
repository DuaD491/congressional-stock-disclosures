"""Compare ticket size pairs for one fixed GNB portfolio variant.

Canonical inputs:

- historical: ``ml_baseline_events_spycandidate``
- live: ``ml_live_events_spyclean``
- VIX: ``market_vix_daily_cboe``
- active feature variant: ``exact_trade_size_sector_unknown``

For test year Y, the requested Gaussian NB variant is fitted through Y minus 2. The q90
and q95 score thresholds come from Y minus 1, and Y is evaluated once. Every
sizing arm uses the same selected signals and starts with EUR 12,000. The
default registered grid is:

- EUR 125/250;
- EUR 250/500;
- EUR 375/750;
- EUR 500/1,000;
- EUR 750/1,500.

The first number is the q90 to q95 ticket and the second is the q95 plus ticket.
Entries use the next available stock close after the event entry date,
positions are held for 20 stock sessions, unaffordable orders are dropped,
and costs are zero.

This is a retrospective sizing sensitivity over development years 2020 to 2026.
It does not select a deployable ticket size or provide untouched holdout
evidence. The optional dense grid spaces the smaller ticket between user
supplied endpoints, retains registered ticket pairs inside that range, and
keeps the larger ticket at twice the smaller amount.
"""

from __future__ import annotations

import argparse
import base64
import html
import json
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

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
from ml_core.datasets import load_combined_events
from ml_core.portfolio import (
    build_price_lookup,
    load_prices,
    load_spy_prices,
    spy_monthly_dca_return,
)
from portfolio_cost_capacity_sweep import CAPITAL, HOLD, build_intents
from portfolio_finance_statistics import calculate_statistics
from traded_score_spike_analysis import select_traded


MODEL = "gaussian_nb_log1p"


def model_name_for_variant(variant: str) -> str:
    if variant == "baseline":
        return "gaussian_nb"
    if variant == "log1p":
        return "gaussian_nb_log1p"
    raise ValueError(f"unsupported GNB variant: {variant}")


SIZING_GRID = (
    ("half_125_250", 0.5, 125.0, 250.0),
    ("standard_250_500", 1.0, 250.0, 500.0),
    ("one_half_375_750", 1.5, 375.0, 750.0),
    ("doubled_500_1000", 2.0, 500.0, 1000.0),
    ("tripled_750_1500", 3.0, 750.0, 1500.0),
)
SIZING_COLUMNS = ["sizing", "multiplier", "q90_notional", "q95_notional"]


def dense_sizing_grid(
    *,
    points: int,
    min_q90_notional: float,
    max_q90_notional: float,
) -> tuple[tuple[str, float, float, float], ...]:
    """Return a dense grid that retains registered ticket size anchors."""
    if points < 2:
        raise ValueError("dense sizing grid needs at least two points")
    if min_q90_notional <= 0 or max_q90_notional <= min_q90_notional:
        raise ValueError("dense sizing endpoints must satisfy 0 < min < max")
    q90_values = np.linspace(
        float(min_q90_notional),
        float(max_q90_notional),
        int(points),
    )
    anchors = [
        q90
        for _name, _multiplier, q90, _q95 in SIZING_GRID
        if min_q90_notional <= q90 <= max_q90_notional
    ]
    if points < len(anchors):
        raise ValueError(
            "dense sizing grid needs at least as many points as registered "
            "ticket pairs inside the requested range"
        )
    used_indices: set[int] = set()
    for anchor in anchors:
        candidates = [
            index for index in range(len(q90_values))
            if index not in used_indices
        ]
        nearest = min(
            candidates,
            key=lambda index: abs(float(q90_values[index]) - anchor),
        )
        q90_values[nearest] = float(anchor)
        used_indices.add(nearest)
    q90_values.sort()
    rows = []
    for index, q90 in enumerate(q90_values, start=1):
        q90 = round(float(q90), 0)
        q95 = q90 * 2.0
        rows.append(
            (
                f"dense_{index:02d}_{q90:.2f}_{q95:.2f}",
                q90 / 250.0,
                q90,
                q95,
            )
        )
    if len({row[2] for row in rows}) != points:
        raise ValueError("dense sizing grid produced duplicate ticket amounts")
    return tuple(rows)


def sizing_frame(
    grid: tuple[tuple[str, float, float, float], ...] = SIZING_GRID,
) -> pd.DataFrame:
    """Return one ordered sizing grid as a data frame."""
    return pd.DataFrame(grid, columns=SIZING_COLUMNS)


def build_notional_intents(
    selected: pd.DataFrame,
    grid: tuple[tuple[str, float, float, float], ...] = SIZING_GRID,
    *,
    model: str = MODEL,
) -> pd.DataFrame:
    """Duplicate identical selected signals across one sizing grid."""
    base = build_intents(selected).reset_index(drop=True)
    base["intent_id"] = np.arange(len(base), dtype=int)
    base["model"] = model
    parts: list[pd.DataFrame] = []
    for sizing, _multiplier, q90, q95 in grid:
        arm = base.copy()
        arm["sizing"] = sizing
        arm["setup"] = f"{model}__{sizing}"
        arm["notional"] = np.where(
            selected["band"].to_numpy() == "q95_plus",
            float(q95),
            float(q90),
        )
        parts.append(arm)
    if not parts:
        raise ValueError("notional sizing grid is empty")
    return pd.concat(parts, ignore_index=True)


def attach_sizing_metadata(
    frame: pd.DataFrame,
    grid: tuple[tuple[str, float, float, float], ...] = SIZING_GRID,
) -> pd.DataFrame:
    """Attach ticket amounts and preserve the registered sizing order."""
    result = frame.merge(
        sizing_frame(grid),
        on="sizing",
        how="left",
        validate="many_to_one",
    )
    if result["multiplier"].isna().any():
        raise ValueError("result contains an unknown sizing label")
    order = ["multiplier"]
    if "test_year" in result.columns:
        order.append("test_year")
    return result.sort_values(order).reset_index(drop=True)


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
                "captured_signal_share",
                "confidence_95",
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
            "t_statistic_unadjusted",
            "p_value_two_sided_unadjusted",
        }:
            display[column] = display[column].map(
                lambda value: "" if pd.isna(value) else f"{value:.3f}"
            )
    return display.to_html(index=False, border=0, escape=True)


def _scale(value: float, low: float, high: float, start: float, size: float) -> float:
    if np.isclose(low, high):
        return start + size / 2.0
    return start + size * (value - low) / (high - low)


def render_curve_svg(statistics: pd.DataFrame) -> str:
    """Render mean excess with t intervals and captured signal share."""
    ordered = statistics.sort_values("multiplier").reset_index(drop=True)
    if len(ordered) > 10:
        return render_dense_curve_svg(ordered)
    width, height = 1100, 680
    left, right = 105.0, 45.0
    plot_width = width - left - right
    x_values = np.linspace(left + 70, width - right - 70, len(ordered))

    excess_values = np.concatenate(
        [
            ordered["confidence_95_low_unadjusted"].to_numpy(dtype=float),
            ordered["confidence_95_high_unadjusted"].to_numpy(dtype=float),
            np.array([0.0]),
        ]
    )
    y_low = float(np.floor(excess_values.min() * 20.0) / 20.0)
    y_high = float(np.ceil(excess_values.max() * 20.0) / 20.0)
    if np.isclose(y_low, y_high):
        y_low -= 0.05
        y_high += 0.05
    top_y, top_height = 85.0, 310.0
    bottom_y, bottom_height = 485.0, 120.0

    def y_excess(value: float) -> float:
        return top_y + top_height - _scale(
            value, y_low, y_high, 0.0, top_height
        )

    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
        f'height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<style>text{font-family:Arial,sans-serif;fill:#10233f}'
        '.title{font-size:22px;font-weight:700}.axis{font-size:12px}'
        '.label{font-size:13px;font-weight:700}.note{font-size:11px;'
        'fill:#526579}</style>',
        '<text x="45" y="36" class="title">Fixed EUR 12,000 portfolio: '
        'ticket size sensitivity</text>',
        '<text x="45" y="58" class="note">Bars show mean annual excess versus '
        'monthly SPY. Whiskers are unadjusted 95% annual t intervals.</text>',
    ]

    for tick in np.linspace(y_low, y_high, 6):
        y = y_excess(float(tick))
        elements.append(
            f'<line x1="{left}" y1="{y:.1f}" x2="{width-right}" '
            f'y2="{y:.1f}" stroke="#d8e0e8" stroke-width="1"/>'
        )
        elements.append(
            f'<text x="{left-12}" y="{y+4:.1f}" text-anchor="end" '
            f'class="axis">{tick:.0%}</text>'
        )
    zero_y = y_excess(0.0)
    elements.append(
        f'<line x1="{left}" y1="{zero_y:.1f}" x2="{width-right}" '
        f'y2="{zero_y:.1f}" stroke="#34495e" stroke-width="2"/>'
    )

    bar_width = min(105.0, plot_width / max(len(ordered), 1) * 0.55)
    for x, row in zip(x_values, ordered.itertuples(index=False), strict=True):
        mean_y = y_excess(float(row.mean_excess))
        base_y = y_excess(0.0)
        rect_y = min(mean_y, base_y)
        rect_height = max(abs(base_y - mean_y), 1.0)
        color = "#19775f" if row.mean_excess >= 0 else "#b33a2b"
        elements.append(
            f'<rect x="{x-bar_width/2:.1f}" y="{rect_y:.1f}" '
            f'width="{bar_width:.1f}" height="{rect_height:.1f}" '
            f'fill="{color}" rx="3"/>'
        )
        ci_low_y = y_excess(float(row.confidence_95_low_unadjusted))
        ci_high_y = y_excess(float(row.confidence_95_high_unadjusted))
        elements.extend(
            [
                f'<line x1="{x:.1f}" y1="{ci_high_y:.1f}" x2="{x:.1f}" '
                f'y2="{ci_low_y:.1f}" stroke="#10233f" stroke-width="2"/>',
                f'<line x1="{x-12:.1f}" y1="{ci_high_y:.1f}" '
                f'x2="{x+12:.1f}" y2="{ci_high_y:.1f}" '
                f'stroke="#10233f" stroke-width="2"/>',
                f'<line x1="{x-12:.1f}" y1="{ci_low_y:.1f}" '
                f'x2="{x+12:.1f}" y2="{ci_low_y:.1f}" '
                f'stroke="#10233f" stroke-width="2"/>',
                f'<text x="{x:.1f}" y="{mean_y-9:.1f}" text-anchor="middle" '
                f'class="label">{row.mean_excess:.1%}</text>',
            ]
        )

    elements.append(
        '<text x="45" y="447" class="title" font-size="18">'
        'Mean captured signal share</text>'
    )
    for x, row in zip(x_values, ordered.itertuples(index=False), strict=True):
        capture = float(row.mean_captured_signal_share)
        bar_y = bottom_y + bottom_height * (1.0 - capture)
        elements.append(
            f'<rect x="{x-bar_width/2:.1f}" y="{bar_y:.1f}" '
            f'width="{bar_width:.1f}" height="{bottom_y+bottom_height-bar_y:.1f}" '
            f'fill="#5b86b3" rx="3"/>'
        )
        elements.append(
            f'<text x="{x:.1f}" y="{bar_y-8:.1f}" text-anchor="middle" '
            f'class="label">{capture:.1%}</text>'
        )
        label = f"{int(row.q90_notional)}/{int(row.q95_notional)}"
        elements.append(
            f'<text x="{x:.1f}" y="632" text-anchor="middle" '
            f'class="label">{html.escape(label)}</text>'
        )
        elements.append(
            f'<text x="{x:.1f}" y="650" text-anchor="middle" '
            f'class="note">{row.multiplier:g}x tickets</text>'
        )
    elements.extend(
        [
            f'<line x1="{left}" y1="{bottom_y+bottom_height:.1f}" '
            f'x2="{width-right}" y2="{bottom_y+bottom_height:.1f}" '
            f'stroke="#34495e" stroke-width="1.5"/>',
            '<text x="18" y="255" class="axis" transform="rotate(-90 18 255)">'
            'Mean annual excess</text>',
            '<text x="18" y="575" class="axis" transform="rotate(-90 18 575)">'
            'Captured share</text>',
            "</svg>",
        ]
    )
    return "".join(elements)


def render_dense_curve_svg(ordered: pd.DataFrame) -> str:
    """Render a readable line chart for a dense ticket size grid."""
    width, height = 1280, 760
    left, right = 105.0, 55.0
    plot_width = width - left - right
    q90 = ordered["q90_notional"].to_numpy(dtype=float)
    x_values = np.array(
        [_scale(value, q90.min(), q90.max(), left, plot_width) for value in q90]
    )
    excess = ordered["mean_excess"].to_numpy(dtype=float)
    ci_low = ordered["confidence_95_low_unadjusted"].to_numpy(dtype=float)
    ci_high = ordered["confidence_95_high_unadjusted"].to_numpy(dtype=float)
    capture = ordered["mean_captured_signal_share"].to_numpy(dtype=float)
    all_excess = np.concatenate([ci_low, ci_high, np.array([0.0])])
    y_low = float(np.floor(all_excess.min() * 20.0) / 20.0)
    y_high = float(np.ceil(all_excess.max() * 20.0) / 20.0)
    if np.isclose(y_low, y_high):
        y_low -= 0.05
        y_high += 0.05
    top_y, top_height = 105.0, 330.0
    bottom_y, bottom_height = 535.0, 125.0

    def y_excess(value: float) -> float:
        return top_y + top_height - _scale(
            value, y_low, y_high, 0.0, top_height
        )

    def y_capture(value: float) -> float:
        return bottom_y + bottom_height * (1.0 - value)

    def points(xs: np.ndarray, ys: np.ndarray) -> str:
        return " ".join(
            f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys, strict=True)
        )

    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
        f'height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<style>text{font-family:Arial,sans-serif;fill:#10233f}'
        '.title{font-size:24px;font-weight:700}.axis{font-size:12px}'
        '.label{font-size:13px;font-weight:700}.note{font-size:12px;'
        'fill:#526579}</style>',
        '<text x="45" y="38" class="title">Portfolio ticket size curve</text>',
        '<text x="45" y="62" class="note">Fixed EUR 12,000 capital and '
        'unchanged model selections. The shaded area is the unadjusted '
        'annual 95% interval.</text>',
    ]
    for tick in np.linspace(y_low, y_high, 6):
        y = y_excess(float(tick))
        elements.extend(
            [
                f'<line x1="{left}" y1="{y:.1f}" x2="{width-right}" '
                f'y2="{y:.1f}" stroke="#d8e0e8" stroke-width="1"/>',
                f'<text x="{left-12}" y="{y+4:.1f}" text-anchor="end" '
                f'class="axis">{tick:.0%}</text>',
            ]
        )
    band_x = np.concatenate([x_values, x_values[::-1]])
    band_y = np.concatenate(
        [
            np.array([y_excess(value) for value in ci_high]),
            np.array([y_excess(value) for value in ci_low[::-1]]),
        ]
    )
    mean_y = np.array([y_excess(value) for value in excess])
    elements.extend(
        [
            f'<polygon points="{points(band_x, band_y)}" fill="#9bc9bb" '
            'fill-opacity="0.45"/>',
            f'<polyline points="{points(x_values, mean_y)}" '
            'fill="none" stroke="#13795b" stroke-width="4" '
            'stroke-linejoin="round"/>',
        ]
    )
    for x, y in zip(x_values, mean_y, strict=True):
        elements.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" '
            'fill="#13795b" stroke="#ffffff" stroke-width="1.5"/>'
        )
    best_index = int(np.nanargmax(excess))
    best_x = x_values[best_index]
    best_y = mean_y[best_index]
    best_q90 = ordered.iloc[best_index]["q90_notional"]
    best_q95 = ordered.iloc[best_index]["q95_notional"]
    elements.extend(
        [
            f'<line x1="{best_x:.1f}" y1="{best_y-8:.1f}" '
            f'x2="{best_x:.1f}" y2="{best_y-42:.1f}" '
            'stroke="#10233f" stroke-width="1.5"/>',
            f'<text x="{best_x:.1f}" y="{best_y-51:.1f}" '
            f'text-anchor="middle" class="label">Observed maximum '
            f'{excess[best_index]:.1%}</text>',
            f'<text x="{best_x:.1f}" y="{best_y-34:.1f}" '
            f'text-anchor="middle" class="note">EUR {best_q90:,.0f}/'
            f'{best_q95:,.0f}</text>',
        ]
    )
    zero_y = y_excess(0.0)
    elements.append(
        f'<line x1="{left}" y1="{zero_y:.1f}" x2="{width-right}" '
        f'y2="{zero_y:.1f}" stroke="#34495e" stroke-width="1.5"/>'
    )
    capture_y = np.array([y_capture(value) for value in capture])
    elements.extend(
        [
            '<text x="45" y="495" class="title" font-size="19">'
            'Mean captured signal share</text>',
            f'<polyline points="{points(x_values, capture_y)}" '
            'fill="none" stroke="#527fab" stroke-width="4" '
            'stroke-linejoin="round"/>',
        ]
    )
    for x, y in zip(x_values, capture_y, strict=True):
        elements.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" '
            'fill="#527fab" stroke="#ffffff" stroke-width="1.5"/>'
        )
    tick_indices = np.unique(
        np.rint(np.linspace(0, len(ordered) - 1, 7)).astype(int)
    )
    for index in tick_indices:
        x = x_values[index]
        small = ordered.iloc[index]["q90_notional"]
        large = ordered.iloc[index]["q95_notional"]
        elements.extend(
            [
                f'<line x1="{x:.1f}" y1="{bottom_y+bottom_height:.1f}" '
                f'x2="{x:.1f}" y2="{bottom_y+bottom_height+7:.1f}" '
                'stroke="#34495e" stroke-width="1"/>',
                f'<text x="{x:.1f}" y="685" text-anchor="middle" '
                f'class="label">{small:,.0f}/{large:,.0f}</text>',
            ]
        )
    elements.extend(
        [
            f'<line x1="{left}" y1="{bottom_y+bottom_height:.1f}" '
            f'x2="{width-right}" y2="{bottom_y+bottom_height:.1f}" '
            'stroke="#34495e" stroke-width="1.5"/>',
            '<text x="640" y="725" text-anchor="middle" class="axis">'
            'EUR ticket pair: q90 to q95 / q95 plus</text>',
            '<text x="20" y="285" class="axis" '
            'transform="rotate(-90 20 285)">Mean annual excess</text>',
            '<text x="20" y="625" class="axis" '
            'transform="rotate(-90 20 625)">Captured share</text>',
            "</svg>",
        ]
    )
    return "".join(elements)


def render_html(
    yearly: pd.DataFrame,
    summary: pd.DataFrame,
    statistics: pd.DataFrame,
    curve_svg: str,
    *,
    gnb_variant: str = "baseline",
) -> str:
    """Return a plain language interpretation page.

    The curve is embedded as a self-contained base64 ``data:`` image URI so the
    page renders with no separate file request (an external ``<img src>`` shows
    a blank chart in sandboxed viewers). The standalone ``.svg`` is still
    written beside the HTML for direct figure use.
    """
    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    curve_data_uri = (
        "data:image/svg+xml;base64,"
        + base64.b64encode(curve_svg.encode("utf-8")).decode("ascii")
    )
    summary_columns = [
        "q90_notional",
        "q95_notional",
        "multiplier",
        "years",
        "signals",
        "mean_profit_eur",
        "mean_return",
        "median_return",
        "mean_spy",
        "mean_excess",
        "positive_excess_years",
        "mean_sharpe",
        "worst_drawdown",
        "fills",
        "cash_drops",
        "captured_signal_share",
        "mean_open_positions",
    ]
    stats_columns = [
        "q90_notional",
        "q95_notional",
        "n_years",
        "mean_excess",
        "median_excess",
        "annual_excess_standard_deviation",
        "annual_excess_standard_error",
        "t_statistic_unadjusted",
        "p_value_two_sided_unadjusted",
        "confidence_95_low_unadjusted",
        "confidence_95_high_unadjusted",
    ]
    yearly_columns = [
        "test_year",
        "q90_notional",
        "q95_notional",
        "signals",
        "profit_eur",
        "portfolio_return",
        "spy_monthly_dca_return",
        "excess_vs_monthly_spy",
        "sharpe",
        "max_drawdown",
        "fills",
        "cash_drops",
        "captured_signal_share",
        "avg_open_positions",
    ]
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>Portfolio ticket size sensitivity</title>
<style>
body{{font-family:Arial,sans-serif;background:#f4f6f8;color:#10233f;margin:0}}
main{{max-width:1500px;margin:auto;padding:30px}} section{{background:#fff;
border:1px solid #d7e0e8;padding:20px;margin:18px 0}} p,li{{line-height:1.5}}
.note{{border-left:5px solid #13795b;background:#eaf6f1;padding:13px 17px}}
.warn{{border-left-color:#b66b00;background:#fff4df}} table{{width:100%;
border-collapse:collapse;font-size:12px}} th{{background:#e8edf3}} th,td{{
padding:7px;border-bottom:1px solid #d8e0e8;text-align:right}}
th:first-child,td:first-child{{text-align:left}} img{{width:100%;height:auto}}
@media(max-width:900px){{main{{padding:14px;overflow-x:auto}}}}
</style></head><body><main>
<h1>How ticket size changes the fixed GNB portfolio</h1>
<p>Generated {html.escape(generated)}. Complete years 2020 to 2025 are
summarized; partial 2026 is shown only in the yearly table.</p>
<div class="note"><b>Only the ticket amount changes.</b> Every arm starts with
EUR 12,000 and uses the same {html.escape(gnb_variant)} GNB scores, validation thresholds, selected
signals, entry rule, and twenty session holding period. The q90 to q95 band
receives the smaller ticket and q95 plus receives the larger ticket.</div>
<section><h2>Result curve</h2>
<img src="{curve_data_uri}" alt="Ticket size sensitivity chart">
<p>A larger ticket raises exposure per filled trade but also causes more
signals to be skipped when cash is unavailable. The captured share panel shows
this effect directly.</p></section>
<section><h2>Portfolio summary</h2>
{_format_table(summary[summary_columns])}</section>
<section><h2>Annual finance statistics</h2>
{_format_table(statistics[stats_columns])}
<p>The t statistic and interval use only six annual observations. They are
unadjusted and descriptive.</p></section>
<section><h2>Every year</h2>
{_format_table(yearly[yearly_columns])}</section>
<section><h2>Why the older runs were rerun</h2>
<ul>
<li>The old EUR 125/250 test used the older 2022 to 2026 data and portfolio
implementation under
<code>gnb_experiments/portfolio_hold20_half_notional/</code>.</li>
<li>The older EUR 250/500 versus EUR 500/1,000 diagnostic used 2022 to 2025,
transaction costs, and an earlier data snapshot under
<code>notional_scaling_12k/</code>.</li>
<li>The capital scaling diagnostic changed total capital while keeping tickets
fixed. It answers a different question and is not part of this curve.</li>
</ul></section>
<div class="note warn"><b>Limits:</b> all ticket sizes were compared after
observing these development years. The highest observed mean is not an
optimum selected from validation data. Larger tickets change concentration, fills, and
drawdown. Costs, taxes, FX, liquidity, and market impact remain excluded.
Overlapping trades and repeated experiments are not corrected by the annual
t interval.</div>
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
    parser.add_argument(
        "--gnb-variant", default="baseline", choices=("baseline", "log1p")
    )
    parser.add_argument(
        "--dense-grid-points",
        type=int,
        help="use a dense linear q90 ticket grid instead of the registered grid",
    )
    parser.add_argument("--min-q90-notional", type=float, default=125.0)
    parser.add_argument("--max-q90-notional", type=float, default=1000.0)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise SystemExit(
            f"refusing to overwrite non-empty result directory: {args.output_dir}"
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    grid = (
        dense_sizing_grid(
            points=args.dense_grid_points,
            min_q90_notional=args.min_q90_notional,
            max_q90_notional=args.max_q90_notional,
        )
        if args.dense_grid_points is not None
        else SIZING_GRID
    )
    model = model_name_for_variant(args.gnb_variant)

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
    intents = build_notional_intents(selected, grid, model=model)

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

    yearly_parts: list[pd.DataFrame] = []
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
        yearly_parts.append(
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

    yearly = attach_sizing_metadata(
        pd.concat(yearly_parts, ignore_index=True),
        grid,
    )
    summary = attach_sizing_metadata(
        summarize_portfolios(
            yearly, complete_through_year=args.complete_through_year
        ),
        grid,
    )
    statistics = attach_sizing_metadata(
        calculate_statistics(
            yearly,
            model=model,
            complete_through_year=args.complete_through_year,
        ),
        grid,
    )

    yearly.to_csv(args.output_dir / "notional_sizing_yearly.csv", index=False)
    summary.to_csv(args.output_dir / "notional_sizing_summary.csv", index=False)
    statistics.to_csv(
        args.output_dir / "notional_sizing_finance_statistics.csv", index=False
    )
    curve_svg = render_curve_svg(statistics)
    (args.output_dir / "notional_sizing_curve.svg").write_text(
        curve_svg, encoding="utf-8"
    )
    (args.output_dir / "notional_sizing_curve.html").write_text(
        render_html(
            yearly,
            summary,
            statistics,
            curve_svg,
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
                "analysis": "fixed GNB notional sizing curve",
                "active_feature_variant": args.active_feature_variant,
                "model": model,
                "gnb_variant": args.gnb_variant,
                "fit_rule": "train through Y-2; thresholds Y-1; test Y once",
                "capital": args.capital,
                "sizing_grid": [
                    {
                        "label": label,
                        "multiplier": multiplier,
                        "q90_q95": q90,
                        "q95_plus": q95,
                    }
                    for label, multiplier, q90, q95 in grid
                ],
                "hold_sessions": HOLD,
                "costs": 0.0,
                "complete_through_year": args.complete_through_year,
                "warning": "retrospective development-year sizing sensitivity",
            },
        ),
    )
    print(
        json.dumps(
            {
                "output_dir": str(args.output_dir),
                "summary": summary.to_dict("records"),
                "finance_statistics": statistics.to_dict("records"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
