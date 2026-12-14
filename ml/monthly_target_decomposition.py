"""Decompose the 20-session SPY-excess target by filing month.

Canonical inputs:

- historical: ``ml_baseline_events_spycandidate``
- live: ``ml_live_events_spyclean``
- VIX: ``market_vix_daily_cboe``
- active feature variant: ``exact_trade_size_sector_unknown``

This is a descriptive diagnostic, not a model-selection experiment. It shows
whether the filed-month pattern comes from stock returns, SPY returns, or their
difference. It also evaluates a leakage-safe month-only baseline: for each test
year, month scores are estimated using earlier years only.

Run from the repository root:

    PYTHONPATH=ml .venv/bin/python ml/monthly_target_decomposition.py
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
from sklearn.metrics import roc_auc_score

from ml_core.data_canon import (
    CANONICAL_ACTIVE_FEATURE_VARIANT,
    CANONICAL_SAME_CLOSE_TABLES,
    CANONICAL_VIX_TABLE,
    run_stamp,
    write_run_stamp,
)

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

RETURN_COLS = [
    "forward_return_20d",
    "benchmark_return_20d",
    "excess_return_20d",
    "label_excess_20d",
]


def prepare_events(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate target arithmetic and derive outcome flags."""
    missing = sorted(set(["filed_date", *RETURN_COLS]) - set(frame.columns))
    if missing:
        raise ValueError(f"missing required columns: {missing}")

    out = frame.copy()
    out["filed_date"] = pd.to_datetime(out["filed_date"], errors="coerce")
    for col in RETURN_COLS:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out = out.dropna(subset=["filed_date", *RETURN_COLS]).copy()
    if out.empty:
        raise ValueError("no fully labeled rows remain")

    out["year"] = out["filed_date"].dt.year.astype(int)
    derived_month = out["filed_date"].dt.month.astype(int)
    if "filed_month" in out:
        stored_month = pd.to_numeric(out["filed_month"], errors="coerce")
        mismatched = stored_month.notna() & (stored_month != derived_month)
        if mismatched.any():
            raise ValueError(
                f"{int(mismatched.sum())} filed_month values disagree with filed_date"
            )
    out["filed_month"] = derived_month

    expected_excess = out["forward_return_20d"] - out["benchmark_return_20d"]
    if not np.allclose(
        expected_excess,
        out["excess_return_20d"],
        atol=1e-10,
        rtol=1e-8,
    ):
        delta = (expected_excess - out["excess_return_20d"]).abs()
        raise ValueError(
            "excess_return_20d does not equal stock minus SPY; "
            f"max absolute difference={delta.max():.12g}"
        )

    expected_label = (out["excess_return_20d"] > 0).astype(int)
    if not np.array_equal(
        expected_label.to_numpy(),
        out["label_excess_20d"].astype(int).to_numpy(),
    ):
        raise ValueError("label_excess_20d is not exactly excess_return_20d > 0")

    out["stock_positive"] = out["forward_return_20d"] > 0
    out["beat_spy"] = out["excess_return_20d"] > 0
    out["beat_spy_but_lost_money"] = out["beat_spy"] & ~out["stock_positive"]
    out["made_money_but_lost_to_spy"] = out["stock_positive"] & ~out["beat_spy"]
    return out


def summarize_groups(frame: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    """Return transparent outcome metrics for each requested group."""
    rows: list[dict[str, float | int | str]] = []
    for keys, group in frame.groupby(group_cols, sort=True, observed=True):
        key_values = keys if isinstance(keys, tuple) else (keys,)
        row = dict(zip(group_cols, key_values))
        n = len(group)
        excess = group["excess_return_20d"]
        excess_se = float(excess.std(ddof=1) / np.sqrt(n)) if n > 1 else np.nan
        row.update(
            {
                "n_events": int(n),
                "unique_tickers": (
                    int(group["ticker_normalized"].nunique())
                    if "ticker_normalized" in group
                    else np.nan
                ),
                "mean_stock_return_20d": float(group["forward_return_20d"].mean()),
                "mean_spy_return_20d": float(group["benchmark_return_20d"].mean()),
                "mean_excess_return_20d": float(excess.mean()),
                "median_excess_return_20d": float(excess.median()),
                "excess_std": float(excess.std(ddof=1)),
                "naive_excess_ci_low": float(excess.mean() - 1.96 * excess_se),
                "naive_excess_ci_high": float(excess.mean() + 1.96 * excess_se),
                "beat_spy_rate": float(group["beat_spy"].mean()),
                "stock_positive_rate": float(group["stock_positive"].mean()),
                "beat_spy_but_lost_money_n": int(
                    group["beat_spy_but_lost_money"].sum()
                ),
                "beat_spy_but_lost_money_rate": float(
                    group["beat_spy_but_lost_money"].mean()
                ),
                "made_money_but_lost_to_spy_n": int(
                    group["made_money_but_lost_to_spy"].sum()
                ),
                "made_money_but_lost_to_spy_rate": float(
                    group["made_money_but_lost_to_spy"].mean()
                ),
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)


def month_only_walkforward(
    frame: pd.DataFrame,
    *,
    start_year: int,
    end_year: int,
) -> pd.DataFrame:
    """Score each test year using prior-years' month win rates only."""
    rows: list[dict[str, float | int | str]] = []
    for year in range(start_year, end_year + 1):
        train = frame[frame["year"] < year]
        test = frame[frame["year"] == year]
        if train.empty or test.empty:
            continue

        fallback = float(train["beat_spy"].mean())
        month_rates = train.groupby("filed_month")["beat_spy"].mean()
        scores = test["filed_month"].map(month_rates).fillna(fallback)
        labels = test["beat_spy"].astype(int)
        auc = (
            float(roc_auc_score(labels, scores))
            if labels.nunique() == 2 and scores.nunique() > 1
            else np.nan
        )

        best_month = int(
            month_rates.rename_axis("filed_month")
            .reset_index(name="rate")
            .sort_values(["rate", "filed_month"], ascending=[False, True])
            .iloc[0]["filed_month"]
        )
        picked = test[test["filed_month"] == best_month]
        rows.append(
            {
                "test_year": year,
                "train_through": year - 1,
                "train_rows": int(len(train)),
                "test_rows": int(len(test)),
                "month_only_auc": auc,
                "best_prior_month": best_month,
                "best_prior_month_name": MONTH_NAMES[best_month],
                "best_prior_month_train_win_rate": float(month_rates.loc[best_month]),
                "best_month_test_n": int(len(picked)),
                "best_month_test_win_rate": (
                    float(picked["beat_spy"].mean()) if len(picked) else np.nan
                ),
                "test_base_win_rate": float(test["beat_spy"].mean()),
                "best_month_test_win_rate_lift": (
                    float(picked["beat_spy"].mean() - test["beat_spy"].mean())
                    if len(picked)
                    else np.nan
                ),
                "best_month_test_mean_excess": (
                    float(picked["excess_return_20d"].mean())
                    if len(picked)
                    else np.nan
                ),
            }
        )
    return pd.DataFrame(rows)


def month_stability(month_year: pd.DataFrame) -> pd.DataFrame:
    """Summarize how stable each calendar month is across complete years."""
    rows = []
    for month, group in month_year.groupby("filed_month", sort=True):
        rows.append(
            {
                "filed_month": int(month),
                "month": MONTH_NAMES[int(month)],
                "years": int(group["year"].nunique()),
                "equal_year_mean_excess": float(
                    group["mean_excess_return_20d"].mean()
                ),
                "yearly_excess_std": float(
                    group["mean_excess_return_20d"].std(ddof=1)
                ),
                "positive_excess_years": int(
                    (group["mean_excess_return_20d"] > 0).sum()
                ),
                "equal_year_mean_win_rate": float(group["beat_spy_rate"].mean()),
                "min_year_win_rate": float(group["beat_spy_rate"].min()),
                "max_year_win_rate": float(group["beat_spy_rate"].max()),
            }
        )
    return pd.DataFrame(rows)


def _percent_table(frame: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = frame.copy()
    for col in cols:
        if col in out:
            out[col] = out[col].map(
                lambda value: "" if pd.isna(value) else f"{100 * value:.2f}%"
            )
    return out


def _heatmap_table(
    month_year: pd.DataFrame, value_col: str, *, percentage: bool = True
) -> str:
    pivot = month_year.pivot(
        index="filed_month", columns="year", values=value_col
    ).reindex(range(1, 13))
    pivot.index = [MONTH_NAMES[index] for index in pivot.index]
    if percentage:
        pivot = pivot.map(
            lambda value: "" if pd.isna(value) else f"{100 * value:.2f}%"
        )
    return pivot.to_html(classes="heatmap", border=0)


def render_html(
    *,
    overall: pd.DataFrame,
    month_year: pd.DataFrame,
    stability: pd.DataFrame,
    walkforward: pd.DataFrame,
    rows_all: int,
    rows_complete: int,
    min_year: int,
    max_year: int,
    complete_min_year: int,
    complete_max_year: int,
    historical_table: str,
    live_table: str,
) -> str:
    strongest = overall.sort_values(
        "mean_excess_return_20d", ascending=False
    ).iloc[0]
    weakest = overall.sort_values("mean_excess_return_20d").iloc[0]
    full_walk = walkforward[
        walkforward["test_year"] <= complete_max_year
    ]
    walk_min_year = int(full_walk["test_year"].min())
    walk_max_year = int(full_walk["test_year"].max())
    mean_month_auc = float(full_walk["month_only_auc"].mean())
    positive_auc_years = int((full_walk["month_only_auc"] > 0.5).sum())
    loss_making_winners = int(overall["beat_spy_but_lost_money_n"].sum())
    total_events = int(overall["n_events"].sum())
    total_winners = float(
        (overall["n_events"] * overall["beat_spy_rate"]).sum()
    )
    loss_making_winner_rate = loss_making_winners / total_events
    loss_making_share_of_winners = loss_making_winners / total_winners
    march = stability.loc[stability["filed_month"] == 3].iloc[0]
    december = stability.loc[stability["filed_month"] == 12].iloc[0]

    overall_view = _percent_table(
        overall[
            [
                "month",
                "n_events",
                "mean_stock_return_20d",
                "mean_spy_return_20d",
                "mean_excess_return_20d",
                "beat_spy_rate",
                "stock_positive_rate",
                "beat_spy_but_lost_money_rate",
            ]
        ],
        [
            "mean_stock_return_20d",
            "mean_spy_return_20d",
            "mean_excess_return_20d",
            "beat_spy_rate",
            "stock_positive_rate",
            "beat_spy_but_lost_money_rate",
        ],
    )
    stability_view = _percent_table(
        stability,
        [
            "equal_year_mean_excess",
            "yearly_excess_std",
            "equal_year_mean_win_rate",
            "min_year_win_rate",
            "max_year_win_rate",
        ],
    )
    walk_view = _percent_table(
        walkforward,
        [
            "month_only_auc",
            "best_prior_month_train_win_rate",
            "best_month_test_win_rate",
            "test_base_win_rate",
            "best_month_test_win_rate_lift",
            "best_month_test_mean_excess",
        ],
    )
    if "month_only_auc" in walk_view:
        walk_view["month_only_auc"] = walkforward["month_only_auc"].map(
            lambda value: "" if pd.isna(value) else f"{value:.4f}"
        )

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>Filing-Month Target Decomposition</title>
<style>
:root {{ color-scheme: light; --ink:#10233f; --muted:#58708b; --line:#d8e0e8;
--paper:#fff; --bg:#f4f6f8; --accent:#13795b; }}
* {{ box-sizing:border-box; }} body {{ margin:0; background:var(--bg);
font-family:Arial,sans-serif; color:var(--ink); }} main {{ max-width:1500px;
margin:auto; padding:28px 36px 48px; }} h1 {{ margin:0 0 8px; font-size:32px; }}
h2 {{ margin-top:30px; }} p,li {{ line-height:1.5; }} .sub {{ color:var(--muted); }}
.note {{ border-left:5px solid var(--accent); background:#eaf6f1;
padding:14px 18px; margin:20px 0; }} .warning {{ border-left-color:#b66b00;
background:#fff4df; }} .grid {{ display:grid; grid-template-columns:1fr 1fr;
gap:18px; }} section {{ background:var(--paper); border:1px solid var(--line);
padding:20px; }} table {{ width:100%; border-collapse:collapse; font-size:13px; }}
th {{ background:#e8edf3; text-align:right; }} th:first-child,td:first-child {{
text-align:left; }} td {{ text-align:right; }} th,td {{ padding:8px;
border-bottom:1px solid var(--line); white-space:nowrap; }}
code {{ background:#edf1f5; padding:2px 5px; }}
@media (max-width:900px) {{ .grid {{ grid-template-columns:1fr; }}
main {{ padding:18px; overflow-x:auto; }} }}
</style></head><body><main>
<h1>Filing-Month Target Decomposition</h1>
<p class="sub">Descriptive canonical-data diagnostic, generated
{datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")}.</p>
<div class="note"><b>The current target already is “20-day positive excess.”</b>
For every disclosure, <code>excess = stock 20-day return - SPY 20-day return</code>,
and the label is 1 exactly when that number is above zero. This report asks
whether filing month mainly tracks the stock side, the SPY side, or their gap.</div>
<section><h2>Setup</h2>
<p><b>Inputs:</b> <code>{html.escape(historical_table)}</code> and
<code>{html.escape(live_table)}</code>. The full labeled sample contains
{rows_all:,} rows from {min_year} through {max_year}. Pooled month summaries use
{rows_complete:,} rows from complete years
{complete_min_year}&ndash;{complete_max_year}; later partial years are
shown only in the year-by-month and walk-forward tables.</p>
<p>This is not a tuned feature experiment and it does not change the model.
The month-only walk-forward estimates each month's win rate from years before
the test year, then scores the test year without using its outcomes.</p></section>
<section><h2>Main result</h2>
<ul>
<li><b>Month changes the outcome distribution.</b> The strongest pooled month
was {strongest['month']} at {100 * strongest['mean_excess_return_20d']:.2f}%
mean excess; the weakest was {weakest['month']} at
{100 * weakest['mean_excess_return_20d']:.2f}%.</li>
<li><b>Some of the pattern repeats.</b> December was positive in
{int(december['positive_excess_years'])}/{int(december['years'])} complete
years. March was positive in
{int(march['positive_excess_years'])}/{int(march['years'])}.</li>
<li><b>But month alone is weak.</b> The prior-years-only month baseline had
mean AUC {mean_month_auc:.4f} over complete test years
{walk_min_year}&ndash;{walk_max_year} and
beat 0.50 in {positive_auc_years}/{len(full_walk)} years. It contains some
seasonal information, but cannot explain the model's ranking by itself.</li>
<li><b>The relative-return label rarely rewards an outright loss:</b>
{loss_making_winners:,} of {total_events:,} rows
({100 * loss_making_winner_rate:.2f}%) beat SPY while losing money. These are
{100 * loss_making_share_of_winners:.2f}% of all positive-excess labels.</li>
</ul>
<p><b>Interpretation:</b> filed month can help because the probability and
size of beating SPY vary across the calendar. This can reflect market regime,
stock mix, filing behavior, or recurring seasonality. It does not mean the
month itself causes performance.</p>
<p><b>Open question:</b> this report does not identify which explanation is
responsible. That mechanism is outside the current thesis scope and is left
open. A later diagnostic could compare month patterns after controlling for
year, sector, VIX regime, and disclosure volume, without changing the current
model based on the same development years.</p></section>
<section><h2>What happened in each filing month?</h2>
<p><b>Beat SPY but lost money</b> means the stock return was negative but less
negative than SPY. A high value would support the concern that the target
sometimes rewards loss-making trades during weak market windows.</p>
{overall_view.to_html(index=False, border=0)}
</section>
<div class="grid">
<section><h2>Mean excess by year and month</h2>
{_heatmap_table(month_year, "mean_excess_return_20d")}</section>
<section><h2>Beat-SPY rate by year and month</h2>
{_heatmap_table(month_year, "beat_spy_rate")}</section>
</div>
<section><h2>Month stability across complete years</h2>
<p>A month is more credible when its sign and win rate are reasonably stable
across years, not when one unusual year creates the average.</p>
{stability_view.to_html(index=False, border=0)}</section>
<section><h2>Month-only walk-forward baseline</h2>
<p>An AUC near 0.50 means calendar month alone has little broad ranking power.
The “best prior month” is selected from earlier years only; its test-year lift
shows whether the historical seasonal pattern repeated.</p>
{walk_view.to_html(index=False, border=0)}</section>
<section><h2>Target history</h2>
<ul>
<li><b>Current/main target, already active:</b>
<code>excess_return_20d &gt; 0</code>, meaning the stock beat SPY over 20
trading sessions.</li>
<li><b>Previously tested:</b> the raw target
<code>forward_return_20d &gt; 0</code>, meaning the stock merely rose. It was
kept secondary because market-wide gains can make this easier without showing
relative skill.</li>
<li><b>Proposed but not yet run:</b> the dual hurdle
<code>excess_return_20d &gt; 0 AND forward_return_20d &gt; 0</code>. This
would refuse to call a loss-making trade successful even when it lost less
than SPY.</li>
</ul></section>
<section><h2>How this relates to the earlier month tests</h2>
<p>The earlier ablations were mixed, not a simple “month always helps” result.
For the older shallow-MLP experiment, removing month improved AUC and
top-decile excess, while one-hot month produced the stronger draft portfolio.
For the retrospective GNB 3/2/2 experiment, removing both month and committee
one-hots raised AUC but reduced top-decile excess. Those runs used older data
and different complete model setups, so they should not be treated as a clean
current-data month effect. The present report isolates what the target itself
does by month.</p></section>
<div class="note warning"><b>Caveats:</b> months are not causal explanations.
They can proxy market regimes, sector composition, filing behavior, or sample
coverage. Twenty-session outcomes overlap and rows are clustered, so the
naive row-level intervals in the CSV are descriptive only. These years are
retrospective development data, not a fresh holdout.</div>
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
    parser.add_argument("--start-year", type=int, default=2020)
    parser.add_argument("--end-year", type=int, default=2025)
    parser.add_argument("--complete-through-year", type=int, default=2025)
    parser.add_argument("--output-dir")
    args = parser.parse_args(argv)

    if args.output_dir:
        out = Path(args.output_dir)
    else:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        out = Path(
            "generated_results"
        ) / f"monthly_target_decomposition_{stamp}"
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
    all_events = prepare_events(events)
    events = all_events[
        all_events["year"].between(args.start_year, args.end_year)
    ].copy()
    complete = events[events["year"] <= args.complete_through_year].copy()

    overall = summarize_groups(complete, ["filed_month"])
    overall.insert(1, "month", overall["filed_month"].map(MONTH_NAMES))
    month_year = summarize_groups(events, ["year", "filed_month"])
    month_year.insert(2, "month", month_year["filed_month"].map(MONTH_NAMES))
    complete_month_year = month_year[
        month_year["year"] <= args.complete_through_year
    ].copy()
    stability = month_stability(complete_month_year)
    walkforward = month_only_walkforward(
        all_events, start_year=args.start_year, end_year=args.end_year
    )

    overall.to_csv(out / "month_overall.csv", index=False)
    month_year.to_csv(out / "month_by_year.csv", index=False)
    stability.to_csv(out / "month_stability.csv", index=False)
    walkforward.to_csv(out / "month_only_walkforward.csv", index=False)

    report = render_html(
        overall=overall,
        month_year=month_year,
        stability=stability,
        walkforward=walkforward,
        rows_all=len(events),
        rows_complete=len(complete),
        min_year=int(events["year"].min()),
        max_year=int(events["year"].max()),
        complete_min_year=int(complete["year"].min()),
        complete_max_year=int(complete["year"].max()),
        historical_table=args.historical_table,
        live_table=args.live_table,
    )
    (out / "monthly_target_decomposition.html").write_text(
        report, encoding="utf-8"
    )
    provenance = run_stamp(
        tables={
            "historical": args.historical_table,
            "live": args.live_table,
            "vix": args.vix_table,
        },
        db_path=args.db_path,
        extra={
            "active_feature_variant": args.active_feature_variant,
            "start_year": args.start_year,
            "end_year": args.end_year,
            "complete_through_year": args.complete_through_year,
            "analysis": "descriptive month decomposition and prior-years-only month baseline",
        },
    )
    write_run_stamp(out / "run_config.json", provenance)

    strongest = overall.sort_values(
        "mean_excess_return_20d", ascending=False
    ).iloc[0]
    weakest = overall.sort_values("mean_excess_return_20d").iloc[0]
    full_walk = walkforward[
        walkforward["test_year"] <= args.complete_through_year
    ]
    summary = {
        "output_dir": str(out),
        "analysis_years": [
            int(events["year"].min()),
            int(events["year"].max()),
        ],
        "rows_analysis_range": len(events),
        "complete_years": [
            int(complete["year"].min()),
            int(complete["year"].max()),
        ],
        "complete_rows": len(complete),
        "strongest_month": strongest["month"],
        "strongest_month_mean_excess": strongest["mean_excess_return_20d"],
        "weakest_month": weakest["month"],
        "weakest_month_mean_excess": weakest["mean_excess_return_20d"],
        "mean_month_only_auc_complete_years": float(
            full_walk["month_only_auc"].mean()
        ),
        "month_only_auc_above_half_years": int(
            (full_walk["month_only_auc"] > 0.5).sum()
        ),
        "complete_walkforward_years": int(len(full_walk)),
        "beat_spy_but_lost_money_rate": float(
            complete["beat_spy_but_lost_money"].mean()
        ),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
