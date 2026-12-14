"""Attribute fixed GNB test-year results to filing months.

Canonical inputs:

- historical: ``ml_baseline_events_spycandidate``
- live: ``ml_live_events_spyclean``
- VIX: ``market_vix_daily_cboe``
- active feature variant: ``exact_trade_size_sector_unknown``

For each outer test year Y (2020-2026), the requested Gaussian NB variant is fitted on
all labeled rows through Y-1 and scores Y once. The test-year top decile is
then decomposed by filing month:

    annual selected excess
      = weighted same-month universe excess (calendar component)
      + weighted selected-minus-universe excess (selection component)

This is retrospective attribution, not model selection or causal evidence.
Partial 2026 is reported separately.

Run from the repository root:

    PYTHONPATH=ml .venv/bin/python ml/selected_month_contribution_analysis.py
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

from ml_core.data_canon import (
    CANONICAL_ACTIVE_FEATURE_VARIANT,
    CANONICAL_SAME_CLOSE_TABLES,
    CANONICAL_VIX_TABLE,
    run_stamp,
    write_run_stamp,
)
from ml_core.event_frame import add_derived_match_flags, apply_training_buckets
from ml_core.gnb_features import build_gnb_design_matrices
from ml_core.models import model_specs, score_model

TARGET = "label_excess_20d"
EXCESS = "excess_return_20d"
STOCK_RETURN = "forward_return_20d"
SPY_RETURN = "benchmark_return_20d"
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
    parser.add_argument("--top-quantile", type=float, default=0.90)
    parser.add_argument("--top-tickers", type=int, default=100)
    parser.add_argument("--top-names", type=int, default=50)
    parser.add_argument(
        "--gnb-variant",
        choices=("baseline", "log1p"),
        default="baseline",
    )
    parser.add_argument("--output-dir")
    return parser


def select_top_quantile(
    scores: np.ndarray, quantile: float = 0.90
) -> tuple[np.ndarray, float]:
    """Select scores at or above the evaluated split's quantile."""
    values = np.asarray(scores, dtype=float)
    if values.ndim != 1 or len(values) == 0:
        raise ValueError("scores must be a non-empty one-dimensional array")
    if not np.isfinite(values).all():
        raise ValueError("scores contain non-finite values")
    if not 0 < quantile < 1:
        raise ValueError("quantile must be strictly between 0 and 1")
    cutoff = float(np.quantile(values, quantile))
    return values >= cutoff, cutoff


def attribute_selected_months(
    test: pd.DataFrame,
    scores: np.ndarray,
    *,
    test_year: int,
    quantile: float = 0.90,
) -> tuple[pd.DataFrame, dict[str, float | int | str]]:
    """Decompose one year's selected excess into calendar and selection parts."""
    required = {
        "filed_date",
        TARGET,
        EXCESS,
        STOCK_RETURN,
        SPY_RETURN,
    }
    missing = sorted(required - set(test.columns))
    if missing:
        raise ValueError(f"missing required test columns: {missing}")
    if len(test) != len(scores):
        raise ValueError("test rows and scores have different lengths")

    frame = test.copy()
    frame["filed_date"] = pd.to_datetime(frame["filed_date"], errors="coerce")
    if frame["filed_date"].isna().any():
        raise ValueError("test contains invalid filed_date values")
    frame["filed_month"] = frame["filed_date"].dt.month.astype(int)
    for col in [TARGET, EXCESS, STOCK_RETURN, SPY_RETURN]:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    if frame[[TARGET, EXCESS, STOCK_RETURN, SPY_RETURN]].isna().any().any():
        raise ValueError("test contains missing target or return values")

    selected_mask, cutoff = select_top_quantile(scores, quantile)
    frame["_score"] = np.asarray(scores, dtype=float)
    frame["_selected"] = selected_mask
    selected_total = int(selected_mask.sum())
    if selected_total == 0:
        raise ValueError("top-quantile selection is empty")

    rows: list[dict[str, float | int | str]] = []
    for month in sorted(frame["filed_month"].unique()):
        universe = frame[frame["filed_month"] == month]
        selected = universe[universe["_selected"]]
        if selected.empty:
            continue
        selected_n = len(selected)
        weight = selected_n / selected_total
        selected_excess = float(selected[EXCESS].mean())
        universe_excess = float(universe[EXCESS].mean())
        selection_lift = selected_excess - universe_excess
        rows.append(
            {
                "test_year": int(test_year),
                "filed_month": int(month),
                "month": MONTH_NAMES[int(month)],
                "universe_n": int(len(universe)),
                "selected_n": int(selected_n),
                "selected_share_of_year": float(weight),
                "score_cutoff": cutoff,
                "cutoff_tie_n": int(
                    np.isclose(frame["_score"], cutoff, rtol=0.0, atol=1e-12).sum()
                ),
                "selected_mean_score": float(selected["_score"].mean()),
                "universe_mean_stock_return": float(
                    universe[STOCK_RETURN].mean()
                ),
                "universe_mean_spy_return": float(universe[SPY_RETURN].mean()),
                "universe_mean_excess": universe_excess,
                "selected_mean_stock_return": float(
                    selected[STOCK_RETURN].mean()
                ),
                "selected_mean_spy_return": float(selected[SPY_RETURN].mean()),
                "selected_mean_excess": selected_excess,
                "selected_win_rate": float(selected[TARGET].mean()),
                "selection_lift_vs_same_month": selection_lift,
                "total_annual_contribution": float(weight * selected_excess),
                "calendar_contribution": float(weight * universe_excess),
                "selection_contribution": float(weight * selection_lift),
            }
        )

    monthly = pd.DataFrame(rows)
    if monthly.empty:
        raise ValueError("no selected month rows were produced")

    total_contribution = float(monthly["total_annual_contribution"].sum())
    calendar_component = float(monthly["calendar_contribution"].sum())
    selection_component = float(monthly["selection_contribution"].sum())
    selected = frame[frame["_selected"]]
    direct_excess = float(selected[EXCESS].mean())
    if not np.isclose(total_contribution, direct_excess, atol=1e-12):
        raise AssertionError("monthly contributions do not reproduce annual excess")
    if not np.isclose(
        calendar_component + selection_component,
        direct_excess,
        atol=1e-12,
    ):
        raise AssertionError("calendar + selection components do not reproduce excess")

    absolute = monthly["total_annual_contribution"].abs()
    absolute_sum = float(absolute.sum())
    top_positive = monthly.sort_values(
        "total_annual_contribution", ascending=False
    ).iloc[0]
    top_negative = monthly.sort_values("total_annual_contribution").iloc[0]
    summary: dict[str, float | int | str] = {
        "test_year": int(test_year),
        "test_rows": int(len(frame)),
        "selected_rows": selected_total,
        "selected_share": float(selected_total / len(frame)),
        "score_cutoff": cutoff,
        "cutoff_tie_n": int(
            np.isclose(frame["_score"], cutoff, rtol=0.0, atol=1e-12).sum()
        ),
        "selected_mean_stock_return": float(selected[STOCK_RETURN].mean()),
        "selected_mean_spy_return": float(selected[SPY_RETURN].mean()),
        "selected_mean_excess": direct_excess,
        "selected_win_rate": float(selected[TARGET].mean()),
        "calendar_component": calendar_component,
        "selection_component": selection_component,
        "positive_result": int(direct_excess > 0),
        "positive_contribution_months": int(
            (monthly["total_annual_contribution"] > 0).sum()
        ),
        "negative_contribution_months": int(
            (monthly["total_annual_contribution"] < 0).sum()
        ),
        "largest_positive_month": str(top_positive["month"]),
        "largest_positive_contribution": float(
            top_positive["total_annual_contribution"]
        ),
        "largest_negative_month": str(top_negative["month"]),
        "largest_negative_contribution": float(
            top_negative["total_annual_contribution"]
        ),
        "largest_absolute_month_share": (
            float(absolute.max() / absolute_sum) if absolute_sum else 0.0
        ),
        "absolute_month_concentration_hhi": (
            float(((absolute / absolute_sum) ** 2).sum())
            if absolute_sum
            else 0.0
        ),
    }
    return monthly, summary


def summarize_months(monthly: pd.DataFrame, complete_through_year: int) -> pd.DataFrame:
    """Equal-year summary of selected monthly outcomes for complete years."""
    complete = monthly[monthly["test_year"] <= complete_through_year]
    rows = []
    for month, group in complete.groupby("filed_month", sort=True):
        rows.append(
            {
                "filed_month": int(month),
                "month": MONTH_NAMES[int(month)],
                "years_present": int(group["test_year"].nunique()),
                "total_selected_rows": int(group["selected_n"].sum()),
                "equal_year_mean_selected_excess": float(
                    group["selected_mean_excess"].mean()
                ),
                "equal_year_mean_universe_excess": float(
                    group["universe_mean_excess"].mean()
                ),
                "equal_year_mean_selection_lift": float(
                    group["selection_lift_vs_same_month"].mean()
                ),
                "equal_year_mean_annual_contribution": float(
                    group["total_annual_contribution"].mean()
                ),
                "positive_selected_years": int(
                    (group["selected_mean_excess"] > 0).sum()
                ),
                "positive_contribution_years": int(
                    (group["total_annual_contribution"] > 0).sum()
                ),
            }
        )
    return pd.DataFrame(rows)


def fit_and_attribute_year(
    events: pd.DataFrame,
    *,
    test_year: int,
    quantile: float,
    top_tickers: int,
    top_names: int,
    gnb_variant: str = "baseline",
) -> tuple[pd.DataFrame, dict[str, float | int | str]]:
    """Fit through Y-1, score Y once, and attribute its selected top decile."""
    fit = events[events["year"] < test_year].copy()
    test = events[events["year"] == test_year].copy()
    if fit.empty or test.empty:
        raise ValueError(f"empty fit or test split for {test_year}")
    fit, test, _duplicate = apply_training_buckets(
        fit,
        test,
        test,
        top_tickers=top_tickers,
        top_names=top_names,
    )
    fit = add_derived_match_flags(fit)
    test = add_derived_match_flags(test)
    fit_x, test_x, _duplicate_x, _feature_names = build_gnb_design_matrices(
        fit,
        test,
        test,
        variant=gnb_variant,
    )
    model = clone(dict(model_specs())["gaussian_nb"])
    model.fit(fit_x, fit[TARGET].to_numpy(dtype=int))
    scores = score_model(model, test_x)
    monthly, summary = attribute_selected_months(
        test,
        scores,
        test_year=test_year,
        quantile=quantile,
    )
    summary.update(
        {
            "fit_year_min": int(fit["year"].min()),
            "fit_year_max": int(fit["year"].max()),
            "fit_rows": int(len(fit)),
        }
    )
    return monthly, summary


def _pct(value: object) -> str:
    if pd.isna(value):
        return ""
    return f"{100 * float(value):.2f}%"


def _heatmap(monthly: pd.DataFrame, value: str) -> str:
    pivot = monthly.pivot(
        index="filed_month", columns="test_year", values=value
    ).reindex(range(1, 13))
    pivot.index = [MONTH_NAMES[month] for month in pivot.index]
    return pivot.map(_pct).to_html(border=0)


def render_html(
    monthly: pd.DataFrame,
    yearly: pd.DataFrame,
    month_summary: pd.DataFrame,
    *,
    historical_table: str,
    live_table: str,
    quantile: float,
    gnb_variant: str,
) -> str:
    yearly_view = yearly[
        [
            "test_year",
            "selected_rows",
            "selected_mean_excess",
            "calendar_component",
            "selection_component",
            "largest_positive_month",
            "largest_positive_contribution",
            "largest_negative_month",
            "largest_negative_contribution",
            "largest_absolute_month_share",
        ]
    ].copy()
    for col in [
        "selected_mean_excess",
        "calendar_component",
        "selection_component",
        "largest_positive_contribution",
        "largest_negative_contribution",
        "largest_absolute_month_share",
    ]:
        yearly_view[col] = yearly_view[col].map(_pct)

    month_view = month_summary.copy()
    for col in [
        "equal_year_mean_selected_excess",
        "equal_year_mean_universe_excess",
        "equal_year_mean_selection_lift",
        "equal_year_mean_annual_contribution",
    ]:
        month_view[col] = month_view[col].map(_pct)

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>Selected-Trade Month Contributions</title>
<style>
:root {{ --ink:#10233f; --muted:#58708b; --line:#d7e0e8; --bg:#f4f6f8;
--paper:#fff; --accent:#13795b; }} * {{ box-sizing:border-box; }}
body {{ margin:0; background:var(--bg); color:var(--ink);
font-family:Arial,sans-serif; }} main {{ max-width:1500px; margin:auto;
padding:30px 36px 48px; }} h1 {{ margin:0 0 8px; }} p,li {{
line-height:1.5; }} .sub {{ color:var(--muted); }} section {{
background:var(--paper); border:1px solid var(--line); margin-top:18px;
padding:20px; overflow-x:auto; }} .note {{ border-left:5px solid var(--accent); }}
.grid {{ display:grid; grid-template-columns:1fr 1fr; gap:18px; }}
table {{ width:100%; border-collapse:collapse; font-size:13px; }} th,td {{
padding:8px; border-bottom:1px solid var(--line); text-align:right;
white-space:nowrap; }} th {{ background:#e8edf3; }}
th:first-child,td:first-child {{ text-align:left; }}
code {{ background:#edf1f5; padding:2px 5px; }}
@media(max-width:900px) {{ .grid {{ grid-template-columns:1fr; }} }}
</style></head><body><main>
<h1>Which Months Drive GNB's Positive Test Years?</h1>
<p class="sub">Fixed Gaussian NB with the <code>{gnb_variant}</code> matrix, canonical data, 2020&ndash;2026.</p>
<section class="note"><h2>How to read this</h2>
<p>For each test year Y, GNB is fitted through Y-1 and scores Y once. The
highest-scored {100 * (1 - quantile):.0f}% are grouped by filing month.</p>
<p><code>annual selected excess = calendar component + selection component</code></p>
<ul>
<li><b>Calendar component:</b> what all disclosures in those same months
earned, weighted by where the model placed its picks.</li>
<li><b>Selection component:</b> how much better or worse GNB's picks performed
than all disclosures from the same test-year month.</li>
</ul>
<p>This separates “the month was favorable” from “the model found better
trades inside that month.”</p></section>
<section><h2>Annual decomposition</h2>
{yearly_view.to_html(index=False, border=0)}</section>
<div class="grid">
<section><h2>Contribution to annual selected excess</h2>
{_heatmap(monthly, "total_annual_contribution")}</section>
<section><h2>Selected-minus-universe lift</h2>
{_heatmap(monthly, "selection_lift_vs_same_month")}</section>
</div>
<section><h2>Recurring month behavior, complete years 2020-2025</h2>
{month_view.to_html(index=False, border=0)}</section>
<section><h2>Inputs and limitations</h2>
<p><b>Inputs:</b> <code>{html.escape(historical_table)}</code> and
<code>{html.escape(live_table)}</code>. The top decile is an evaluated-year
ranking diagnostic, not a deployable threshold. It can contain more than
exactly 10% when scores tie at the cutoff.</p>
<p>These are retrospective development years; 2026 is partial. Monthly cells
can contain few selected rows, 20-session outcomes overlap, and repeated
ticker/date exposures are not independent. Political-event explanations are
not tested here. This report identifies when the result occurred, not why.</p>
</section></main></body></html>"""


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.output_dir:
        out = Path(args.output_dir)
    else:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        out = (
            Path("generated_results")
            / f"selected_month_contributions_2020_2026_{stamp}"
        )
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"refusing to overwrite non-empty result directory: {out}")
    out.mkdir(parents=True, exist_ok=True)

    from ml_core.datasets import load_combined_events

    events = load_combined_events(
        SimpleNamespace(
            db_path=args.db_path,
            historical_table=args.historical_table,
            live_table=args.live_table,
            vix_table=args.vix_table,
            active_feature_variant=args.active_feature_variant,
        )
    )

    monthly_frames = []
    yearly_rows = []
    for year in range(args.start_test_year, args.end_test_year + 1):
        print(f"[month attribution] test year {year}", flush=True)
        monthly, summary = fit_and_attribute_year(
            events,
            test_year=year,
            quantile=args.top_quantile,
            top_tickers=args.top_tickers,
            top_names=args.top_names,
            gnb_variant=args.gnb_variant,
        )
        monthly_frames.append(monthly)
        yearly_rows.append(summary)

    month_rows = pd.concat(monthly_frames, ignore_index=True)
    yearly = pd.DataFrame(yearly_rows).sort_values("test_year")
    month_summary = summarize_months(month_rows, args.complete_through_year)

    month_rows.to_csv(out / "year_month_contributions.csv", index=False)
    yearly.to_csv(out / "year_decomposition.csv", index=False)
    month_summary.to_csv(out / "month_summary.csv", index=False)
    (out / "selected_month_contributions.html").write_text(
        render_html(
            month_rows,
            yearly,
            month_summary,
            historical_table=args.historical_table,
            live_table=args.live_table,
            quantile=args.top_quantile,
            gnb_variant=args.gnb_variant,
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
                "model": "gaussian_nb",
                "matrix": (
                    "generic_separate_momentum"
                    if args.gnb_variant == "baseline"
                    else f"gnb_{args.gnb_variant}"
                ),
                "gnb_variant": args.gnb_variant,
                "target": TARGET,
                "return": EXCESS,
                "start_test_year": args.start_test_year,
                "end_test_year": args.end_test_year,
                "complete_through_year": args.complete_through_year,
                "top_quantile": args.top_quantile,
                "fit_rule": "all labeled years strictly before test year",
                "warning": (
                    "retrospective development evidence; partial 2026 separate"
                ),
            },
        ),
    )

    full = yearly[yearly["test_year"] <= args.complete_through_year]
    result = {
        "output_dir": str(out),
        "complete_years": int(len(full)),
        "positive_complete_years": int(full["positive_result"].sum()),
        "mean_selected_excess": float(full["selected_mean_excess"].mean()),
        "mean_calendar_component": float(full["calendar_component"].mean()),
        "mean_selection_component": float(full["selection_component"].mean()),
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
