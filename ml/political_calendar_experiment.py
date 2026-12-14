"""Fixed election-window experiment: does a pre-election disclosure flag add
information beyond the existing filed-month encoding?

Fixed log1p Gaussian NB, chronological walk-forward 2020-2026 (train through
Y-1, evaluate Y). Three pre-registered feature variants:
  current        filed_month (standard log1p matrix)
  election_plus_month  keep filed_month; add fixed election flag
  election_no_month    remove filed_month; add fixed election flag

Reuses ml_core for the split-buckets, the GNB design matrix (extended with
optional extra-numeric / drop-categorical), the estimator, and the metrics.
The election date follows the statutory Tuesday-after-first-Monday rule in
even-numbered years, so no scraped calendar is required. The window is fixed at
60 calendar days and cannot be changed through the CLI.

Canonical inputs:
- historical: ml_core.data_canon.CANONICAL_SAME_CLOSE_TABLES["historical"]
- live: ml_core.data_canon.CANONICAL_SAME_CLOSE_TABLES["live"]
- VIX: ml_core.data_canon.CANONICAL_VIX_TABLE

Writes only a new versioned directory and never changes the research default.
This is retrospective development evidence, not a holdout; 2026 is partial.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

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
from ml_core.datasets import load_combined_events
from ml_core.event_frame import add_derived_match_flags, apply_training_buckets
from ml_core.gnb_features import build_gnb_design_matrices
from ml_core.metrics import evaluate
from ml_core.models import model_specs, score_model
from ml_core.political_calendar_features import (
    ELECTION_FLAG,
    add_election_window_feature,
)

TARGET = "label_excess_20d"
RETURN = "excess_return_20d"

# variant -> (extra_numeric_cols, drop_categorical_cols)
VARIANTS = {
    "current": ((), ()),
    "election_plus_month": ((ELECTION_FLAG,), ()),
    "election_no_month": ((ELECTION_FLAG,), ("filed_month",)),
}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--db-path", default="data/ptr.db")
    p.add_argument("--historical-table", default=CANONICAL_SAME_CLOSE_TABLES["historical"])
    p.add_argument("--live-table", default=CANONICAL_SAME_CLOSE_TABLES["live"])
    p.add_argument("--vix-table", default=CANONICAL_VIX_TABLE)
    p.add_argument("--active-feature-variant", default=CANONICAL_ACTIVE_FEATURE_VARIANT)
    p.add_argument("--start-test-year", type=int, default=2020)
    p.add_argument("--end-test-year", type=int, default=2025)
    p.add_argument("--top-tickers", type=int, default=100)
    p.add_argument("--top-names", type=int, default=50)
    p.add_argument("--output-dir", default=None)
    return p


def _prepare(events, fit_mask, eval_mask, *, top_tickers, top_names):
    fit, test = events.loc[fit_mask].copy(), events.loc[eval_mask].copy()
    if fit.empty or test.empty:
        return None
    fit, test, _dup = apply_training_buckets(fit, test, test, top_tickers=top_tickers, top_names=top_names)
    return add_derived_match_flags(fit), add_derived_match_flags(test)


def _fit_eval(fit, test, extra_numeric, drop_categorical):
    fit_x, _val, test_x, _names = build_gnb_design_matrices(
        fit, test, test, variant="log1p",
        extra_numeric_cols=extra_numeric, drop_categorical_cols=drop_categorical)
    model = clone(dict(model_specs())["gaussian_nb"])
    model.fit(fit_x, fit[TARGET].to_numpy(dtype=int))
    scores = score_model(model, test_x)
    return evaluate(test, scores, target_col=TARGET, return_col=RETURN)


def _flag_descriptive(events, flag) -> list[dict]:
    rows = []
    lab = pd.to_numeric(events[TARGET], errors="coerce")
    exc = pd.to_numeric(events[RETURN], errors="coerce")
    for value in (0, 1):
        m = events[flag].eq(value)
        rows.append({"flag": flag, "flag_value": value, "observations": int(m.sum()),
                     "positive_label_rate": round(float(lab[m].mean()), 4) if m.any() else None,
                     "mean_excess": round(float(exc[m].mean()), 4) if m.any() else None})
    return rows


def _fmt_metric(value: object, *, pct: bool = False) -> str:
    number = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    if pd.isna(number):
        return "n/a"
    return f"{float(number) * 100:.2f}%" if pct else f"{float(number):.4f}"


def _html_table(frame: pd.DataFrame, *, pct_cols: set[str]) -> str:
    headers = "".join(f"<th>{col.replace('_', ' ')}</th>" for col in frame.columns)
    rows = []
    for row in frame.itertuples(index=False, name=None):
        cells = []
        for col, value in zip(frame.columns, row):
            if col in pct_cols:
                text = _fmt_metric(value, pct=True)
            elif isinstance(value, float):
                text = _fmt_metric(value)
            else:
                text = str(value)
            cells.append(f"<td>{text}</td>")
        rows.append(f"<tr>{''.join(cells)}</tr>")
    return f"<table><thead><tr>{headers}</tr></thead><tbody>{''.join(rows)}</tbody></table>"


def _write_html(
    path: Path,
    yearly: pd.DataFrame,
    summary: pd.DataFrame,
    descriptive: pd.DataFrame,
    by_year: pd.DataFrame,
    by_month: pd.DataFrame,
) -> None:
    complete = summary.loc[summary["period"].eq("complete_2020_2025")].copy()
    excluding = summary.loc[
        summary["period"].eq("excluding_2025_and_2026")
    ].copy()
    pct_cols = {
        "auc",
        "top_decile_precision",
        "top_decile_excess",
        "delta_auc_vs_current",
        "delta_precision_vs_current",
        "delta_excess_vs_current",
        "mean_auc",
        "mean_top_decile_precision",
        "mean_top_decile_excess",
        "positive_label_rate",
        "mean_excess",
        "flag_share",
    }
    path.write_text(
        f"""<!doctype html>
<html><head><meta charset="utf-8"><title>Election-window feature experiment</title>
<style>
body{{font-family:Arial,sans-serif;color:#132238;background:#f5f7fa;margin:0}}
main{{max-width:1250px;margin:0 auto;padding:30px}} h1,h2{{color:#0b2545}}
.note,.warn{{padding:14px 16px;border-left:4px solid #26734d;background:#eef8f2;margin:16px 0}}
.warn{{border-color:#b4690e;background:#fff7e6}}
table{{border-collapse:collapse;width:100%;background:white;margin:12px 0 24px}}
th,td{{border:1px solid #d8e0e8;padding:8px;text-align:right}} th:first-child,td:first-child{{text-align:left}}
th{{background:#e9eef4}} code{{background:#edf1f5;padding:2px 4px}}
</style></head><body><main>
<h1>Fixed 60-day election-window feature</h1>
<div class="note"><b>Question:</b> Does marking disclosures filed during the
60 calendar days through a federal general election improve the current
log1p Gaussian NB ranking, and does it contain information beyond
<code>filed_month</code>?</div>
<p><b>Protocol:</b> fixed log1p Gaussian NB; train on every earlier year and
test each year 2020&ndash;2026 once. The election rule is fixed before the run:
Tuesday after the first Monday in November of even years, with a 60-day window.
No alternative window lengths are tested.</p>
<div class="warn"><b>Interpretation:</b> 2020&ndash;2026 are retrospective
development years and 2026 is partial. This is a feature diagnostic, not causal
evidence and not an untouched holdout. A result driven by one election year is
not stable enough to promote.</div>
<h2>Complete-year summary, 2020&ndash;2025</h2>
{_html_table(complete, pct_cols=pct_cols)}
<h2>Sensitivity excluding 2025 and partial 2026</h2>
{_html_table(excluding, pct_cols=pct_cols)}
<h2>Yearly fixed comparison</h2>
{_html_table(yearly, pct_cols=pct_cols)}
<h2>How common is the flag by year?</h2>
{_html_table(by_year, pct_cols=pct_cols)}
<h2>Flagged versus unflagged outcomes</h2>
{_html_table(descriptive, pct_cols=pct_cols)}
<h2>Month overlap</h2>
<p>The flag naturally concentrates in September, October and early November.
The <code>election_no_month</code> variant tests whether it can replace the
broader month encoding rather than merely duplicate it.</p>
{_html_table(by_month, pct_cols=pct_cols)}
</main></body></html>""",
        encoding="utf-8",
    )


def main() -> None:
    args = build_parser().parse_args()
    if args.output_dir is None:
        stamp = datetime.now(tz=timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        args.output_dir = f"generated_results/political_calendar_{stamp}"
    out = Path(args.output_dir)
    if out.exists():
        raise SystemExit(f"refusing to overwrite existing output: {out}")

    events = load_combined_events(args)
    events = events.dropna(subset=[TARGET, RETURN]).copy()
    events = add_election_window_feature(events, window_days=60)
    years = events["year"]

    yearly = []
    for year in range(args.start_test_year, args.end_test_year + 1):
        split = _prepare(events, years < year, years == year, top_tickers=args.top_tickers, top_names=args.top_names)
        if split is None:
            continue
        fit, test = split
        for variant, (extra, drop) in VARIANTS.items():
            m = _fit_eval(fit, test, extra, drop)
            yearly.append({"test_year": year, "test_period": "partial" if year == 2026 else "full",
                           "variant": variant, "auc": m["auc"],
                           "top_decile_precision": m["precision_top_decile"],
                           "top_decile_excess": m["mean_return_top_decile"], "test_rows": int(len(test))})
    yearly = pd.DataFrame(yearly)
    control = yearly.loc[yearly["variant"].eq("current"), [
        "test_year", "auc", "top_decile_precision", "top_decile_excess"
    ]].rename(columns={
        "auc": "control_auc",
        "top_decile_precision": "control_precision",
        "top_decile_excess": "control_excess",
    })
    yearly = yearly.merge(control, on="test_year", how="left", validate="many_to_one")
    yearly["delta_auc_vs_current"] = yearly["auc"] - yearly["control_auc"]
    yearly["delta_precision_vs_current"] = (
        yearly["top_decile_precision"] - yearly["control_precision"]
    )
    yearly["delta_excess_vs_current"] = (
        yearly["top_decile_excess"] - yearly["control_excess"]
    )
    yearly = yearly.drop(columns=["control_auc", "control_precision", "control_excess"])

    def _agg(mask, label):
        rows = []
        for variant in VARIANTS:
            g = yearly.loc[mask & yearly["variant"].eq(variant)]
            if g.empty:
                continue
            rows.append({"period": label, "variant": variant, "years": int(g["test_year"].nunique()),
                         "mean_auc": float(g["auc"].mean()), "mean_top_decile_precision": float(g["top_decile_precision"].mean()),
                         "mean_top_decile_excess": float(g["top_decile_excess"].mean()),
                         "positive_top_decile_years": int((g["top_decile_excess"] > 0).sum())})
        return rows
    summary = pd.DataFrame(_agg(yearly["test_year"] <= 2025, "complete_2020_2025")
                           + _agg(yearly["test_year"] <= 2024, "excluding_2025_and_2026"))
    summary_control = summary.loc[
        summary["variant"].eq("current"),
        [
            "period",
            "mean_auc",
            "mean_top_decile_precision",
            "mean_top_decile_excess",
        ],
    ].rename(
        columns={
            "mean_auc": "control_mean_auc",
            "mean_top_decile_precision": "control_mean_precision",
            "mean_top_decile_excess": "control_mean_excess",
        }
    )
    summary = summary.merge(
        summary_control, on="period", how="left", validate="many_to_one"
    )
    summary["delta_auc_vs_current"] = (
        summary["mean_auc"] - summary["control_mean_auc"]
    )
    summary["delta_precision_vs_current"] = (
        summary["mean_top_decile_precision"] - summary["control_mean_precision"]
    )
    summary["delta_excess_vs_current"] = (
        summary["mean_top_decile_excess"] - summary["control_mean_excess"]
    )
    summary = summary.drop(
        columns=[
            "control_mean_auc",
            "control_mean_precision",
            "control_mean_excess",
        ]
    )

    descriptive = pd.DataFrame(_flag_descriptive(events, ELECTION_FLAG))
    by_year = (
        events.assign(
            filed_year=pd.to_datetime(events["filed_date"], errors="coerce").dt.year
        )
        .groupby("filed_year", as_index=False)
        .agg(
            observations=(ELECTION_FLAG, "size"),
            flagged=(ELECTION_FLAG, "sum"),
            flag_share=(ELECTION_FLAG, "mean"),
        )
    )
    # flag concentration by filed_month (does the flag load on the same months as the signal?)
    month = pd.to_datetime(events["filed_date"], errors="coerce").dt.month
    flag_by_month = (
        pd.DataFrame({"filed_month": month, ELECTION_FLAG: events[ELECTION_FLAG]})
        .groupby("filed_month", as_index=False)
        .agg(
            observations=(ELECTION_FLAG, "size"),
            flagged=(ELECTION_FLAG, "sum"),
            flag_share=(ELECTION_FLAG, "mean"),
        )
    )

    out.mkdir(parents=True)
    yearly.to_csv(out / "yearly_variants.csv", index=False)
    summary.to_csv(out / "variant_summary.csv", index=False)
    descriptive.to_csv(out / "flag_descriptive.csv", index=False)
    by_year.to_csv(out / "flag_share_by_year.csv", index=False)
    flag_by_month.to_csv(out / "flag_share_by_month.csv", index=False)
    _write_html(
        out / "election_window_feature.html",
        yearly,
        summary,
        descriptive,
        by_year,
        flag_by_month,
    )
    write_run_stamp(out / "run_config.json", run_stamp(
        tables={"historical": args.historical_table, "live": args.live_table, "vix": args.vix_table},
        db_path=args.db_path,
        extra={"protocol": "fixed election-window variants; fixed log1p GNB; train through Y-1, test Y",
               "variants": list(VARIANTS), "window_days": 60,
               "election_rule": "Tuesday after the first Monday in November of even years",
               "active_feature_variant": args.active_feature_variant,
               "warning": "2020-2026 retrospective development evidence; 2026 partial; flags are point-in-time"}))

    print("=== variant summary (complete 2020-2025) ===")
    print(summary[summary.period.eq("complete_2020_2025")].to_string(index=False))
    print("\n=== flag descriptive (flag=0 vs flag=1) ===")
    print(descriptive.to_string(index=False))
    print(f"Wrote {out}/")


if __name__ == "__main__":
    main()
