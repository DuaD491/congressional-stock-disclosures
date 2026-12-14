"""Describe outcomes across all ten score groups for fixed plain GNB.

Canonical inputs:

- historical: ``ml_baseline_events_spycandidate``
- live: ``ml_live_events_spyclean``
- VIX: ``market_vix_daily_cboe``
- active feature variant: ``exact_trade_size_sector_unknown``

For each complete test year Y from 2020 to 2025, plain Gaussian Naive Bayes is
fitted through Y minus 2 and scores Y once. Year Y minus 1 passes through the
shared matrix builder so that the chronological matrix protocol stays
consistent, but it does not select a model or cutoff. Test rows are sorted by
score into ten groups of nearly equal size. Decile 1 has the lowest scores and
decile 10 has the highest scores.

The grouping is a descriptive research sort. It uses the complete test year
score distribution and is not a deployable threshold rule. Exact score ties
are assigned in stable input order so that all ten groups remain comparable in
size. This is a fixed plain GNB diagnostic, not a model selection exercise.
"""

from __future__ import annotations

import argparse
import html
import json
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
from ml_core.datasets import load_combined_events, split_year_with_buckets
from ml_core.design import build_design_matrices
from ml_core.models import model_specs, score_model


TARGET_COL = "label_excess_20d"
EXCESS_COL = "excess_return_20d"
STOCK_RETURN_COL = "forward_return_20d"
SPY_RETURN_COL = "benchmark_return_20d"
DECILES = 10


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
        "--active-feature-variant",
        default=CANONICAL_ACTIVE_FEATURE_VARIANT,
    )
    parser.add_argument("--start-test-year", type=int, default=2020)
    parser.add_argument("--end-test-year", type=int, default=2025)
    parser.add_argument("--top-tickers", type=int, default=100)
    parser.add_argument("--top-names", type=int, default=50)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser


def assign_equal_count_deciles(scores: np.ndarray) -> np.ndarray:
    """Assign stable, nearly equal count groups from low to high score."""
    values = np.asarray(scores, dtype=float)
    if values.ndim != 1:
        raise ValueError("scores must be one dimensional")
    if len(values) < DECILES:
        raise ValueError("at least ten scores are required for deciles")
    if not np.isfinite(values).all():
        raise ValueError("scores must all be finite")

    order = np.argsort(values, kind="stable")
    ordered_deciles = (
        np.arange(len(values), dtype=int) * DECILES // len(values)
    ) + 1
    deciles = np.empty(len(values), dtype=int)
    deciles[order] = ordered_deciles
    return deciles


def fit_plain_gnb_scores(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
) -> tuple[np.ndarray, int]:
    """Fit the proposed plain GNB matrix and return test scores."""
    train_x, _validation_x, test_x, feature_names = build_design_matrices(
        train,
        validation,
        test,
        feature_mode="separate_momentum",
    )
    train_x = train_x[:, 1:]
    test_x = test_x[:, 1:]
    model = clone(dict(model_specs())["gaussian_nb"])
    model.fit(train_x, train[TARGET_COL].to_numpy(dtype=int))
    return score_model(model, test_x), len(feature_names) - 1


def evaluate_year(
    events: pd.DataFrame,
    *,
    test_year: int,
    top_tickers: int,
    top_names: int,
) -> pd.DataFrame:
    """Fit through Y minus 2 and summarize every score decile in Y."""
    split = split_year_with_buckets(
        events,
        test_year,
        top_tickers=top_tickers,
        top_names=top_names,
    )
    if split is None:
        raise ValueError(f"{test_year}: score decile split contains an empty frame")
    train, validation, test = split
    scores, feature_count = fit_plain_gnb_scores(train, validation, test)
    required = (TARGET_COL, EXCESS_COL, STOCK_RETURN_COL, SPY_RETURN_COL)
    missing = [column for column in required if column not in test]
    if missing:
        raise ValueError(f"test frame is missing outcome columns: {missing}")

    analyzed = test[list(required)].copy()
    analyzed["score"] = np.asarray(scores, dtype=float)
    analyzed["score_decile"] = assign_equal_count_deciles(scores)
    for column in required:
        analyzed[column] = pd.to_numeric(analyzed[column], errors="raise")
    if analyzed[list(required)].isna().any().any():
        raise ValueError("test outcomes contain missing values")

    rows: list[dict[str, object]] = []
    for decile, group in analyzed.groupby("score_decile", sort=True):
        rows.append(
            {
                "test_year": int(test_year),
                "score_decile": int(decile),
                "score_order": (
                    "lowest" if decile == 1 else "highest" if decile == 10 else ""
                ),
                "model": "gaussian_nb",
                "matrix": "generic_separate_momentum",
                "feature_count": int(feature_count),
                "model_train_through": int(test_year - 2),
                "validation_year": int(test_year - 1),
                "test_events": int(len(test)),
                "events": int(len(group)),
                "event_share": float(len(group) / len(test)),
                "score_min": float(group["score"].min()),
                "score_median": float(group["score"].median()),
                "score_max": float(group["score"].max()),
                "mean_stock_return": float(group[STOCK_RETURN_COL].mean()),
                "mean_spy_return": float(group[SPY_RETURN_COL].mean()),
                "mean_spy_excess": float(group[EXCESS_COL].mean()),
                "median_spy_excess": float(group[EXCESS_COL].median()),
                "beat_spy_rate": float(group[TARGET_COL].mean()),
                "sum_spy_excess": float(group[EXCESS_COL].sum()),
                "beat_spy_events": int(group[TARGET_COL].sum()),
            }
        )
    yearly = pd.DataFrame(rows)
    if set(yearly["score_decile"]) != set(range(1, DECILES + 1)):
        raise AssertionError(f"{test_year}: not all ten score deciles exist")
    if int(yearly["events"].max() - yearly["events"].min()) > 1:
        raise AssertionError(f"{test_year}: score deciles are not balanced")
    return yearly


def summarize_deciles(yearly: pd.DataFrame) -> pd.DataFrame:
    """Summarize each group using equal year and pooled calculations."""
    rows: list[dict[str, object]] = []
    for decile, group in yearly.groupby("score_decile", sort=True):
        events = int(group["events"].sum())
        rows.append(
            {
                "score_decile": int(decile),
                "score_order": (
                    "lowest" if decile == 1 else "highest" if decile == 10 else ""
                ),
                "years": int(group["test_year"].nunique()),
                "total_events": events,
                "mean_event_share": float(group["event_share"].mean()),
                "mean_score": float(group["score_median"].mean()),
                "equal_year_mean_stock_return": float(
                    group["mean_stock_return"].mean()
                ),
                "equal_year_mean_spy_return": float(
                    group["mean_spy_return"].mean()
                ),
                "equal_year_mean_spy_excess": float(
                    group["mean_spy_excess"].mean()
                ),
                "median_year_spy_excess": float(
                    group["mean_spy_excess"].median()
                ),
                "pooled_mean_spy_excess": float(
                    group["sum_spy_excess"].sum() / events
                ),
                "equal_year_beat_spy_rate": float(
                    group["beat_spy_rate"].mean()
                ),
                "pooled_beat_spy_rate": float(
                    group["beat_spy_events"].sum() / events
                ),
                "positive_mean_excess_years": int(
                    group["mean_spy_excess"].gt(0).sum()
                ),
            }
        )
    return pd.DataFrame(rows)


def profile_statistics(summary: pd.DataFrame) -> pd.DataFrame:
    """Return compact checks for an increasing score outcome profile."""
    ordered = summary.sort_values("score_decile")
    if ordered["score_decile"].tolist() != list(range(1, DECILES + 1)):
        raise ValueError("profile summary must contain score deciles 1 through 10")
    excess = ordered["equal_year_mean_spy_excess"].to_numpy(dtype=float)
    ranked_excess = pd.Series(excess).rank(method="average").to_numpy()
    rank_correlation = float(
        np.corrcoef(np.arange(1, DECILES + 1), ranked_excess)[0, 1]
    )
    return pd.DataFrame(
        [
            {
                "years": int(ordered["years"].min()),
                "adjacent_decile_increases": int((np.diff(excess) > 0).sum()),
                "adjacent_decile_comparisons": DECILES - 1,
                "top_minus_bottom_spy_excess": float(excess[-1] - excess[0]),
                "top_half_minus_bottom_half_spy_excess": float(
                    excess[5:].mean() - excess[:5].mean()
                ),
                "decile_rank_correlation": rank_correlation,
            }
        ]
    )


def _pct(value: object) -> str:
    return "" if pd.isna(value) else f"{float(value):.2%}"


def _number(value: object, digits: int = 4) -> str:
    return "" if pd.isna(value) else f"{float(value):.{digits}f}"


def render_html(
    yearly: pd.DataFrame,
    summary: pd.DataFrame,
    profile: pd.DataFrame,
) -> str:
    """Render the score profile and explain what it can establish."""
    finding = profile.iloc[0]
    summary_rows = []
    for row in summary.itertuples(index=False):
        label = f"{row.score_decile}"
        if row.score_decile == 1:
            label += " (lowest scores)"
        elif row.score_decile == 10:
            label += " (highest scores)"
        summary_rows.append(
            "<tr>"
            f"<td>{html.escape(label)}</td>"
            f"<td class='num'>{row.total_events}</td>"
            f"<td class='num'>{_pct(row.equal_year_mean_stock_return)}</td>"
            f"<td class='num'>{_pct(row.equal_year_mean_spy_return)}</td>"
            f"<td class='num'>{_pct(row.equal_year_mean_spy_excess)}</td>"
            f"<td class='num'>{_pct(row.median_year_spy_excess)}</td>"
            f"<td class='num'>{_pct(row.equal_year_beat_spy_rate)}</td>"
            f"<td class='num'>{row.positive_mean_excess_years}/{row.years}</td>"
            "</tr>"
        )
    yearly_rows = []
    for row in yearly.sort_values(["test_year", "score_decile"]).itertuples(
        index=False
    ):
        yearly_rows.append(
            "<tr>"
            f"<td>{row.test_year}</td><td>{row.score_decile}</td>"
            f"<td class='num'>{row.events}</td>"
            f"<td class='num'>{_pct(row.mean_stock_return)}</td>"
            f"<td class='num'>{_pct(row.mean_spy_return)}</td>"
            f"<td class='num'>{_pct(row.mean_spy_excess)}</td>"
            f"<td class='num'>{_pct(row.beat_spy_rate)}</td>"
            "</tr>"
        )
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Plain GNB score decile profile</title>
<style>
body{{font:15px/1.5 Arial,sans-serif;background:#f3f5f7;color:#14253b;margin:0}}
main{{max-width:1250px;margin:auto;padding:30px}}section{{background:#fff;
border:1px solid #d7dfe7;padding:20px;margin:18px 0}}.note{{border-left:5px solid
#28618f;background:#eaf1f7;padding:14px 18px}}.warn{{border-left-color:#a56816;
background:#fff4df}}.table{{overflow-x:auto}}table{{width:100%;border-collapse:
collapse}}th,td{{padding:7px;border-bottom:1px solid #dce3ea;text-align:left}}
th{{background:#e8edf2}}.num{{text-align:right;white-space:nowrap}}
</style></head><body><main>
<h1>Do returns rise with the plain GNB score?</h1>
<p>For each test year from 2020 to 2025, we fit plain Gaussian Naive Bayes on
data through two years earlier and score the test year once. We then sort that
year into ten groups of almost equal size. Group 1 contains the lowest scores,
while group 10 contains the highest scores.</p>
<div class="note"><b>Profile summary:</b> mean SPY excess rises between
{int(finding.adjacent_decile_increases)} of the 9 adjacent group comparisons.
The highest score group exceeds the lowest score group by
{_pct(finding.top_minus_bottom_spy_excess)}, and the rank correlation between
group number and mean excess is {_number(finding.decile_rank_correlation, 3)}.
These values describe the observed ordering rather than test a new rule.</div>
<section><h2>Equal year comparison</h2><div class="table"><table><thead><tr>
<th>Score group</th><th class="num">Events</th><th class="num">Stock return</th>
<th class="num">SPY return</th><th class="num">SPY excess</th>
<th class="num">Median yearly excess</th><th class="num">Beat SPY rate</th>
<th class="num">Positive years</th></tr></thead>
<tbody>{''.join(summary_rows)}</tbody></table></div></section>
<section><h2>Yearly detail</h2><div class="table"><table><thead><tr>
<th>Year</th><th>Score group</th><th class="num">Events</th>
<th class="num">Stock return</th><th class="num">SPY return</th>
<th class="num">SPY excess</th><th class="num">Beat SPY rate</th></tr></thead>
<tbody>{''.join(yearly_rows)}</tbody></table></div></section>
<div class="note warn"><b>Limits:</b> the groups use each complete test year
score distribution, so they are research groups rather than thresholds known
before the year starts. Exact tied scores are divided in stable row order to
keep the groups similar in size. This descriptive result does not account for
the earlier model and feature search.</div>
</main></body></html>"""


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.start_test_year > args.end_test_year:
        raise SystemExit("start test year must not exceed end test year")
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

    yearly_parts: list[pd.DataFrame] = []
    for test_year in range(args.start_test_year, args.end_test_year + 1):
        print(f"[score deciles] test year {test_year}", flush=True)
        yearly_parts.append(
            evaluate_year(
                events,
                test_year=test_year,
                top_tickers=args.top_tickers,
                top_names=args.top_names,
            )
        )
    yearly = pd.concat(yearly_parts, ignore_index=True)
    summary = summarize_deciles(yearly)
    profile = profile_statistics(summary)

    yearly.to_csv(args.output_dir / "score_deciles_yearly.csv", index=False)
    summary.to_csv(args.output_dir / "score_deciles_summary.csv", index=False)
    profile.to_csv(args.output_dir / "score_decile_profile.csv", index=False)
    (args.output_dir / "score_deciles.html").write_text(
        render_html(yearly, summary, profile), encoding="utf-8"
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
                "analysis": "fixed plain GNB score decile profile",
                "model": "gaussian_nb",
                "matrix": "generic_separate_momentum",
                "target": TARGET_COL,
                "outcome": EXCESS_COL,
                "start_test_year": args.start_test_year,
                "end_test_year": args.end_test_year,
                "fit_rule": "train through Y-2; score Y once",
                "validation_role": "matrix alignment only",
                "score_groups": DECILES,
                "group_assignment": "stable equal count order within each test year",
                "top_tickers": args.top_tickers,
                "top_names": args.top_names,
                "active_feature_variant": args.active_feature_variant,
                "warning": "retrospective descriptive score sort",
            },
        ),
    )
    print(
        json.dumps(
            {
                "output_dir": str(args.output_dir),
                "years": sorted(yearly["test_year"].unique().tolist()),
                "rows": int(len(yearly)),
                "profile": profile.iloc[0].to_dict(),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
