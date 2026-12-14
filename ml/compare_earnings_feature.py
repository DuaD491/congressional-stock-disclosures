"""Council Slot 4 stage 3: projected-earnings-window feature, nested comparison.

Two pre-registered candidates against the plain log1p GNB control (all
constants fixed a priori; see ml_core/earnings_features.py):

  log1p_earn   the projected-event flag added as a GNB feature column
               (main-effect route; attribution says this is likely weak)
  log1p_earn_dup2
               the same projected-event flag added twice, intentionally
               making GNB count it as two independent pieces of evidence
  earn_tilt    identical control scores; the top-decile selection is filled
               from a top-12.5% pool PREFERRING flagged trades (interaction
               route — where the attribution located the effect)

Protocols: fixed yearly walk-forward (train <= Y-2 / validation Y-1 / test Y)
and validation-only nested rolling-origin CV. Registered kill criteria: no
consistent-sign inner-fold top-decile-excess gain over the control, or
redundancy with filed_month (Cramér's V reported). Retrospective over the requested years;
no default changes without the user's approval.
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.naive_bayes import GaussianNB

from ml_core.datasets import load_combined_events, split_year_with_buckets
from ml_core.earnings_features import (
    EARNINGS_FLAG_COL,
    attach_projected_earnings_flag,
    build_earnings_gnb_design_matrices,
    load_earnings_event_dates,
    projection_quality,
    tilt_selection,
)
from ml_core.metrics import evaluate
from ml_core.models import score_model
from nested_walkforward_selection import (
    _prepare,
    aggregate_folds,
    feasible_inner_validation_years,
    select_index,
)

TARGET_COL = "label_excess_20d"
RETURN_COL = "excess_return_20d"
SETUPS = ("log1p_control", "log1p_earn", "log1p_earn_dup2", "earn_tilt")
FILED_MONTH_REDUNDANCY_LIMIT = 0.60


def _scores(
    fit: pd.DataFrame,
    evaluation: pd.DataFrame,
    *,
    include_flag: bool,
    flag_copies: int = 1,
) -> tuple[np.ndarray, int]:
    fit_x, eval_x, _dup, names = build_earnings_gnb_design_matrices(
        fit,
        evaluation,
        evaluation,
        include_flag=include_flag,
        flag_copies=flag_copies,
    )
    model = GaussianNB().fit(fit_x, fit[TARGET_COL].to_numpy(dtype=int))
    return score_model(model, eval_x), len(names)


def _setup_metrics(setup: str, fit: pd.DataFrame, evaluation: pd.DataFrame) -> tuple[dict[str, object], int]:
    include_flag = setup in {"log1p_earn", "log1p_earn_dup2"}
    flag_copies = 2 if setup == "log1p_earn_dup2" else 1
    scores, feature_count = _scores(
        fit,
        evaluation,
        include_flag=include_flag,
        flag_copies=flag_copies,
    )
    metrics = evaluate(evaluation, scores, target_col=TARGET_COL, return_col=RETURN_COL)
    if setup == "earn_tilt":
        mask = tilt_selection(np.asarray(scores), evaluation[EARNINGS_FLAG_COL].to_numpy(dtype=float))
        sel = evaluation[mask]
        ex = pd.to_numeric(sel[RETURN_COL], errors="coerce").dropna()
        metrics = dict(metrics)  # AUC stays the control's (scores unchanged)
        metrics["precision_top_decile"] = float(sel[TARGET_COL].astype(float).mean()) if len(sel) else float("nan")
        metrics["mean_return_top_decile"] = float(ex.mean()) if len(ex) else float("nan")
    return metrics, feature_count


def cramers_v_flag_vs_month(frame: pd.DataFrame) -> float:
    from scipy import stats

    data = frame.copy()
    if "filed_month" not in data.columns:
        if "filed_date" not in data.columns:
            raise ValueError("Cramer's V requires filed_month or filed_date")
        data["filed_month"] = pd.to_datetime(
            data["filed_date"], errors="coerce"
        ).dt.month
    sub = data.dropna(subset=[EARNINGS_FLAG_COL, "filed_month"])
    table = pd.crosstab(sub[EARNINGS_FLAG_COL] > 0, sub["filed_month"].astype(str))
    if table.shape[0] < 2 or table.shape[1] < 2:
        return float("nan")
    chi2 = stats.chi2_contingency(table)[0]
    n = table.to_numpy().sum()
    k = min(table.shape) - 1
    return float(np.sqrt(chi2 / (n * max(k, 1))))


def run_fixed(events: pd.DataFrame, *, start_test_year: int, end_test_year: int,
              top_tickers: int, top_names: int) -> pd.DataFrame:
    rows = []
    for year in range(start_test_year, end_test_year + 1):
        split = split_year_with_buckets(events, year, top_tickers=top_tickers, top_names=top_names)
        if split is None:
            continue
        train, validation, test = split
        for setup in SETUPS:
            val_m, fc = _setup_metrics(setup, train, validation)
            test_m, _ = _setup_metrics(setup, train, test)
            rows.append(
                {
                    "test_year": int(year), "setup": setup, "feature_count": int(fc),
                    "validation_auc": val_m["auc"],
                    "validation_top_decile_excess": val_m["mean_return_top_decile"],
                    "test_auc": test_m["auc"],
                    "test_top_decile_precision": test_m["precision_top_decile"],
                    "test_top_decile_excess": test_m["mean_return_top_decile"],
                }
            )
    return pd.DataFrame(rows)


def run_nested(events: pd.DataFrame, *, start_test_year: int, end_test_year: int,
               top_tickers: int, top_names: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    years = events["year"]
    cand_rows, fold_rows = [], []
    for outer in range(start_test_year, end_test_year + 1):
        inner_years = feasible_inner_validation_years(years.unique(), outer)
        if len(inner_years) < 2 or events[years == outer].empty:
            continue
        per_setup: dict[str, list[dict]] = {s: [] for s in SETUPS}
        for v in inner_years:
            split = _prepare(events, years <= v - 1, years == v, top_tickers=top_tickers, top_names=top_names)
            if split is None:
                continue
            fit_frame, val_frame = split
            for setup in SETUPS:
                m, _ = _setup_metrics(setup, fit_frame, val_frame)
                per_setup[setup].append(m)
                fold_rows.append({"outer_test_year": outer, "inner_validation_year": int(v), "setup": setup,
                                  "val_auc": m["auc"], "val_top_decile_excess": m["mean_return_top_decile"]})
        agg = {}
        for setup in SETUPS:
            agg[setup] = aggregate_folds(per_setup[setup])
        ranked_candidates = [
            {"setup": setup, **agg[setup]} for setup in SETUPS
        ]
        winner = ranked_candidates[select_index(ranked_candidates)]["setup"]
        outer_split = _prepare(events, years < outer, years == outer, top_tickers=top_tickers, top_names=top_names)
        test_m = None
        if outer_split is not None:
            test_m, _ = _setup_metrics(winner, outer_split[0], outer_split[1])
        for setup in SETUPS:
            cand_rows.append(
                {
                    "outer_test_year": outer, "setup": setup, **agg[setup],
                    "selected": setup == winner,
                    "test_auc": test_m["auc"] if (setup == winner and test_m) else np.nan,
                    "test_top_decile_excess": test_m["mean_return_top_decile"] if (setup == winner and test_m) else np.nan,
                }
            )
    return pd.DataFrame(cand_rows), pd.DataFrame(fold_rows)


def decision_summary(
    fixed_summary: pd.DataFrame,
    folds: pd.DataFrame,
) -> dict[str, object]:
    """Fixed deltas and unique-inner-year signs for the registered decision."""
    fixed = fixed_summary.set_index("setup")
    control_excess = float(fixed.loc["log1p_control", "mean_test_top_decile_excess"])
    unique = folds.drop_duplicates(["inner_validation_year", "setup"])
    pivot = unique.pivot(
        index="inner_validation_year", columns="setup", values="val_top_decile_excess"
    )
    result: dict[str, object] = {"control_fixed_excess": control_excess}
    for setup in ("log1p_earn", "log1p_earn_dup2", "earn_tilt"):
        differences = pivot[setup] - pivot["log1p_control"]
        result[f"{setup}_fixed_excess"] = float(
            fixed.loc[setup, "mean_test_top_decile_excess"]
        )
        result[f"{setup}_fixed_delta"] = (
            result[f"{setup}_fixed_excess"] - control_excess
        )
        result[f"{setup}_positive_inner_years"] = int((differences > 1e-12).sum())
        result[f"{setup}_negative_inner_years"] = int((differences < -1e-12).sum())
        result[f"{setup}_tied_inner_years"] = int((differences.abs() <= 1e-12).sum())
    return result


def summarize_flag_outcomes(
    events: pd.DataFrame,
    *,
    start_year: int,
    end_year: int,
) -> pd.DataFrame:
    """Descriptive labeled-event outcomes by projected flag for the test era."""
    sample = events[
        events["year"].between(start_year, end_year)
        & events[TARGET_COL].notna()
        & events[RETURN_COL].notna()
    ].copy()
    sample["projected_flag"] = (
        pd.to_numeric(sample[EARNINGS_FLAG_COL], errors="coerce").fillna(0) > 0
    ).astype(int)
    return (
        sample.groupby("projected_flag", as_index=False)
        .agg(
            trades=(TARGET_COL, "size"),
            good_trades=(TARGET_COL, "sum"),
            good_trade_rate=(TARGET_COL, "mean"),
            mean_excess_return=(RETURN_COL, "mean"),
            median_excess_return=(RETURN_COL, "median"),
        )
        .sort_values("projected_flag", ascending=False)
        .reset_index(drop=True)
    )


def build_html(
    quality: dict,
    cramers_v: float,
    fixed_summary: pd.DataFrame,
    nested: pd.DataFrame,
    folds: pd.DataFrame,
    flag_outcomes: pd.DataFrame,
) -> str:
    def pct(v, d=2):
        return "" if pd.isna(v) else f"{v*100:.{d}f}%"

    fs = "".join(
        f"<tr><td>{r.setup}</td><td class='num'>{r.mean_test_auc:.4f}</td>"
        f"<td class='num'>{pct(r.mean_test_top_decile_excess)}</td>"
        f"<td class='num'>{int(r.positive_test_years)}/{int(r.years)}</td></tr>"
        for r in fixed_summary.itertuples(index=False)
    )
    sel = nested[nested.selected] if not nested.empty else nested
    decision = (
        decision_summary(fixed_summary, folds)
        if not fixed_summary.empty and not folds.empty
        else None
    )
    ns = "".join(
        f"<tr><td>{r.outer_test_year}</td><td><b>{r.setup}</b></td>"
        f"<td class='num'>{pct(r.mean_val_top_decile_excess)}</td>"
        f"<td class='num'>{pct(r.test_top_decile_excess)}</td></tr>"
        for r in sel.itertuples(index=False)
    )
    fo = "".join(
        f"<tr><td>{int(r.projected_flag)}</td><td class='num'>{int(r.trades):,}</td>"
        f"<td class='num'>{int(r.good_trades):,}</td>"
        f"<td class='num'>{pct(r.good_trade_rate)}</td>"
        f"<td class='num'>{pct(r.mean_excess_return)}</td>"
        f"<td class='num'>{pct(r.median_excess_return)}</td></tr>"
        for r in flag_outcomes.itertuples(index=False)
    )
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Projected-earnings-window feature (Slot 4 stage 3)</title>
<style>
:root{{--bg:#f4f6f9;--paper:#fff;--ink:#16212b;--muted:#5b6b7b;--line:#dce3ec;--head:#eef2f7;--warnbg:#fdf3df;--warnln:#caa53d;--warnink:#5c4a18}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--ink);font-family:"Segoe UI",Roboto,Arial,sans-serif;line-height:1.5}}
main{{max-width:940px;margin:0 auto;padding:34px 22px 64px}}h1{{font-size:24px;margin:0 0 4px}}.sub{{color:var(--muted);margin:0 0 16px}}
h2{{font-size:18px;margin:26px 0 6px;padding-bottom:5px;border-bottom:2px solid var(--line)}}p{{color:#33414f;max-width:880px}}
table{{width:100%;border-collapse:collapse;background:var(--paper);border:1px solid var(--line);border-radius:8px;overflow:hidden;font-size:13px;margin:12px 0}}
th,td{{padding:7px 9px;border-bottom:1px solid var(--line);text-align:left}}th{{background:var(--head);font-weight:700;font-size:12px}}
td.num,th.num{{text-align:right;font-variant-numeric:tabular-nums}}
.warn{{background:var(--warnbg);border:1px solid var(--warnln);border-left:5px solid var(--warnln);border-radius:8px;padding:12px 16px;margin:16px 0;color:var(--warnink)}}
code{{background:#eef2f7;border:1px solid var(--line);border-radius:5px;padding:1px 5px;font-size:12px}}
</style></head><body><main>
<h1>Projected-earnings-window feature — the tradable Slot 4 test</h1>
<p class="sub">Flag = the stock's NEXT expected earnings event (last past 8-K 2.02 / 10-Q/10-K + its own median cadence, rolled forward; +7d jitter) falls inside the hold window. Point-in-time by construction.</p>
{f'''<div class="warn"><b>Retrospective duplication diagnostic.</b> <code>log1p_earn_dup2</code> gives GNB two identical copies of the projected flag, intentionally making the model count the signal twice. Compare it with the unchanged control and one-copy feature; do not treat a gain as untouched evidence.</div>''' if decision is not None else '''<div class="warn"><b>Decision: killed by filed-month redundancy pre-check.</b> Model fitting was not run.</div>'''}
<h2>Projection quality (vs actual events; diagnostic only)</h2>
<p>Mapped coverage {pct(quality['coverage'],1)} ({quality['mapped_n']}/{quality['n']} rows) &middot; flag rate {pct(quality['flag_rate'],1)} vs actual in-window rate {pct(quality['actual_rate'],1)} among mapped rows &middot; sensitivity {pct(quality['sensitivity'],1)} &middot; precision {pct(quality['precision'],1)} &middot; Cram&eacute;r's V vs filed_month: <b>{cramers_v:.3f}</b> (registered limit {FILED_MONTH_REDUNDANCY_LIMIT:.2f}).</p>
<h2>Projected flag outcomes ({int(flag_outcomes.attrs.get('start_year', 0))}&ndash;{int(flag_outcomes.attrs.get('end_year', 0))})</h2>
<p><b>Good trade</b> means the stock beat SPY over the 20-session outcome window. This table describes all labeled events in the period, not model-selected trades.</p>
<table><thead><tr><th>Flag</th><th class="num">Trades</th><th class="num">Good trades</th><th class="num">Good rate</th><th class="num">Mean excess</th><th class="num">Median excess</th></tr></thead><tbody>{fo}</tbody></table>
<h2>Fixed comparison over the requested test years</h2>
<table><thead><tr><th>Setup</th><th class="num">Mean test AUC</th><th class="num">Mean test top-decile excess</th><th class="num">Positive years</th></tr></thead><tbody>{fs}</tbody></table>
<h2>Nested rolling-origin selection (validation-only)</h2>
<table><thead><tr><th>Outer year</th><th>Selected</th><th class="num">Mean inner val excess</th><th class="num">Unseen test excess</th></tr></thead><tbody>{ns}</tbody></table>
<div class="warn"><b>Read with care.</b> Release 8-K and 10-Q/10-K filings within 21 days are collapsed to one earnings-cycle anchor before cadence estimation. Registered kill criteria: no consistent-sign inner-fold top-decile-excess gain over the control, or filed_month redundancy. earn_tilt reuses the CONTROL's scores (AUC unchanged) and only re-fills the decile from a top-12.5% pool preferring flagged trades. The requested test years are retrospective development data.</div>
<p class="sub">Source: <code>ml/compare_earnings_feature.py</code>. Data: fixed/nested CSVs in this directory.</p>
</main></body></html>"""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Slot 4 stage 3: projected-earnings feature comparison.")
    parser.add_argument("--db-path", default="data/ptr.db")
    parser.add_argument("--historical-table", default="ml_baseline_events_spycandidate")
    parser.add_argument("--live-table", default="ml_live_events_spyclean")
    parser.add_argument("--events-csv", default="data/processed/edgar_earnings_events.csv")
    parser.add_argument("--start-test-year", type=int, default=2020)
    parser.add_argument("--end-test-year", type=int, default=2025)
    parser.add_argument("--top-tickers", type=int, default=100)
    parser.add_argument("--top-names", type=int, default=50)
    parser.add_argument("--output-dir", default="generated_results/earnings_feature")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    out = Path(args.output_dir)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"refusing to overwrite non-empty result directory: {out}")
    out.mkdir(parents=True, exist_ok=True)

    events_map = load_earnings_event_dates(args.events_csv)
    events = load_combined_events(
        SimpleNamespace(db_path=args.db_path, historical_table=args.historical_table, live_table=args.live_table)
    )
    events = events[events["entry_date"].notna() & events["exit_date"].notna()].copy()
    events["entry_date"] = pd.to_datetime(events["entry_date"])
    events["exit_date"] = pd.to_datetime(events["exit_date"])
    events = attach_projected_earnings_flag(events, events_map)

    flag_outcomes = summarize_flag_outcomes(
        events,
        start_year=args.start_test_year,
        end_year=args.end_test_year,
    )
    flag_outcomes.attrs.update(
        start_year=args.start_test_year,
        end_year=args.end_test_year,
    )

    quality = projection_quality(events, events_map)
    pre2022 = events[events["year"] < args.start_test_year]
    cv = cramers_v_flag_vs_month(pre2022)

    fixed = pd.DataFrame()
    fixed_summary = pd.DataFrame(
        columns=[
            "setup", "years", "mean_test_auc",
            "mean_test_top_decile_excess", "positive_test_years",
        ]
    )
    nested = pd.DataFrame()
    folds = pd.DataFrame()
    if np.isfinite(cv) and cv < FILED_MONTH_REDUNDANCY_LIMIT:
        fixed = run_fixed(events, start_test_year=args.start_test_year, end_test_year=args.end_test_year,
                          top_tickers=args.top_tickers, top_names=args.top_names)
        fixed_summary = (
            fixed.groupby("setup")
            .agg(years=("test_year", "nunique"), mean_test_auc=("test_auc", "mean"),
                 mean_test_top_decile_excess=("test_top_decile_excess", "mean"),
                 positive_test_years=("test_top_decile_excess", lambda s: int((s > 0).sum())))
            .reset_index()
        )
        nested, folds = run_nested(
            events,
            start_test_year=args.start_test_year,
            end_test_year=args.end_test_year,
            top_tickers=args.top_tickers,
            top_names=args.top_names,
        )

    fixed.to_csv(out / "earnings_fixed_yearly.csv", index=False)
    fixed_summary.to_csv(out / "earnings_fixed_summary.csv", index=False)
    nested.to_csv(out / "earnings_nested_candidates.csv", index=False)
    folds.to_csv(out / "earnings_nested_folds.csv", index=False)
    flag_outcomes.to_csv(out / "earnings_flag_outcomes.csv", index=False)
    decision = (
        decision_summary(fixed_summary, folds)
        if not fixed_summary.empty and not folds.empty
        else {"status": "killed_by_filed_month_redundancy"}
    )
    (out / "earnings_feature_diagnostics.json").write_text(
        json.dumps(
            {
                "projection_quality": quality,
                "cramers_v_vs_filed_month": cv,
                "filed_month_redundancy_limit": FILED_MONTH_REDUNDANCY_LIMIT,
                "decision": decision,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (out / "earnings_feature.html").write_text(
        build_html(quality, cv, fixed_summary, nested, folds, flag_outcomes),
        encoding="utf-8",
    )

    print(json.dumps({
        "projection_quality": {k: round(v, 4) for k, v in quality.items()},
        f"flag_outcomes_{args.start_test_year}_{args.end_test_year}": (
            flag_outcomes.round(4).to_dict("records")
        ),
        "cramers_v_vs_filed_month": round(cv, 4) if cv == cv else None,
        "fixed_summary": fixed_summary.round(4).to_dict("records"),
        "nested_selected": (
            nested[nested.selected][["outer_test_year", "setup", "mean_val_top_decile_excess",
                                     "test_top_decile_excess"]].round(4).to_dict("records")
            if not nested.empty else []
        ),
        "output_dir": str(out),
    }, indent=2))


if __name__ == "__main__":
    main()
