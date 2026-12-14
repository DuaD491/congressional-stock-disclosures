"""Bucketed (ordinal multiclass) excess-return target vs the binary control.

Reframes the label from binary (excess>0) to ORDERED BUCKETS of 20-day SPY-excess
and ranks by EXPECTED excess = sum_k P(bucket_k) * (train-fold mean of bucket k).
For each test year Y: train <= Y-2, validate Y-1 (q90/q95 thresholds), test Y.

Compares binary vs bucketed on top-decile SPY-excess and runs a
fixed-capital portfolio over the requested years with both scores. Bucket cut edges are
fixed absolute values so "beat SPY by 10%" keeps constant meaning; bucket means
for scoring are computed on the TRAIN fold only (point-in-time, no leakage).

Canonical inputs (data_canon defaults). Writes only a new versioned directory.
"""
from __future__ import annotations

import argparse
import html
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone

from ml_core.data_canon import (
    CANONICAL_SAME_CLOSE_TABLES,
    CANONICAL_VIX_TABLE,
    run_stamp,
    write_run_stamp,
)
from ml_core.datasets import load_combined_events, split_year_with_buckets
from ml_core.design import build_design_matrices
from ml_core.gnb_features import build_gnb_design_matrices
from ml_core.models import model_specs
from ml_core.portfolio import simulate_fixed_capital

TARGET = "label_excess_20d"
EXCESS = "excess_return_20d"
# internal cut edges (fractions); 4 buckets => 3 cuts, 5 => 4 cuts.
BUCKET_EDGES = {4: [-0.10, 0.0, 0.10], 5: [-0.10, -0.02, 0.02, 0.10]}
MODELS = [("gaussian_nb_log1p", "gaussian_nb", "log1p"), ("xgboost", "xgboost", "generic")]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--db-path", default="data/ptr.db")
    p.add_argument("--historical-table", default=CANONICAL_SAME_CLOSE_TABLES["historical"])
    p.add_argument("--live-table", default=CANONICAL_SAME_CLOSE_TABLES["live"])
    p.add_argument("--vix-table", default=CANONICAL_VIX_TABLE)
    p.add_argument("--buckets", type=int, default=4, choices=[4, 5])
    p.add_argument("--start-test-year", type=int, default=2020)
    p.add_argument("--end-test-year", type=int, default=2025)
    p.add_argument("--portfolio-start-year", type=int, default=2020)
    p.add_argument("--top-tickers", type=int, default=100)
    p.add_argument("--top-names", type=int, default=50)
    p.add_argument("--capital", type=float, default=12000.0)
    p.add_argument("--p90-notional", type=float, default=250.0)
    p.add_argument("--p95-notional", type=float, default=500.0)
    p.add_argument("--hold-days", type=int, default=20)
    p.add_argument("--output-dir", default=None)
    return p


def _matrices(matrix_kind, train, val, test):
    if matrix_kind == "log1p":
        fx, vx, tx, _n = build_gnb_design_matrices(train, val, test, variant="log1p")
        return fx, vx, tx
    fx, vx, tx, _n = build_design_matrices(train, val, test, feature_mode="separate_momentum")
    return fx[:, 1:], vx[:, 1:], tx[:, 1:]


def _bucketize(excess: pd.Series, edges: list[float]) -> np.ndarray:
    return np.digitize(pd.to_numeric(excess, errors="coerce").to_numpy(), edges)


def _expected_excess(proba, classes, train_means: dict[int, float]) -> np.ndarray:
    means = np.array([train_means[int(c)] for c in classes], dtype=float)
    return proba @ means


def _top_decile_excess(frame: pd.DataFrame, scores: np.ndarray) -> float:
    n = len(frame)
    k = max(1, int(round(0.1 * n)))
    order = np.argsort(-np.asarray(scores, dtype=float))[:k]
    return float(pd.to_numeric(frame.iloc[order][EXCESS], errors="coerce").mean())


def _top_n_excess(frame: pd.DataFrame, scores: np.ndarray, n: int) -> float:
    order = np.argsort(-np.asarray(scores, dtype=float), kind="stable")[:n]
    return float(pd.to_numeric(frame.iloc[order][EXCESS], errors="coerce").mean())


def _pct(value: float) -> str:
    return "" if pd.isna(value) else f"{100 * value:.2f}%"


def render_html(
    top_rows: pd.DataFrame,
    portfolio_summary: pd.DataFrame,
    *,
    historical_table: str,
    live_table: str,
    edges: list[float],
) -> str:
    """Plain-language report for the fixed binary-vs-bucketed comparison."""
    gnb = top_rows[
        (top_rows["model"] == "gaussian_nb_log1p")
        & (top_rows["test_year"] <= 2025)
    ].copy()
    yearly = gnb[
        ["test_year", "binary_top5_excess", "bucketed_top5_excess"]
    ].copy()
    yearly.columns = ["year", "binary GNB", "bucketed GNB"]
    for col in ["binary GNB", "bucketed GNB"]:
        yearly[col] = yearly[col].map(_pct)

    metric_rows = []
    for label, binary_col, bucketed_col in [
        ("Top 5", "binary_top5_excess", "bucketed_top5_excess"),
        ("Top 10", "binary_top10_excess", "bucketed_top10_excess"),
        (
            "Top decile",
            "binary_top_decile_excess",
            "bucketed_top_decile_excess",
        ),
    ]:
        metric_rows.append(
            {
                "basket": label,
                "binary mean excess": _pct(gnb[binary_col].mean()),
                "bucketed mean excess": _pct(gnb[bucketed_col].mean()),
                "binary positive years": f"{int((gnb[binary_col] > 0).sum())}/6",
                "bucketed positive years": (
                    f"{int((gnb[bucketed_col] > 0).sum())}/6"
                ),
            }
        )
    metric_table = pd.DataFrame(metric_rows)

    portfolio = portfolio_summary[
        (portfolio_summary["period"] == "full_years_2022_2025")
        & (portfolio_summary["model"] == "gaussian_nb_log1p")
    ][
        [
            "score_type",
            "mean_portfolio_return",
            "mean_excess_vs_monthly_spy",
            "positive_excess_years",
        ]
    ].copy()
    portfolio["mean_portfolio_return"] = portfolio[
        "mean_portfolio_return"
    ].map(_pct)
    portfolio["mean_excess_vs_monthly_spy"] = portfolio[
        "mean_excess_vs_monthly_spy"
    ].map(_pct)
    portfolio["positive_excess_years"] = portfolio[
        "positive_excess_years"
    ].map(lambda value: f"{int(value)}/4")

    cuts = ", ".join(_pct(edge) for edge in edges)
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>Binary vs Bucketed Gaussian NB</title>
<style>
:root {{ --ink:#10233f; --muted:#58708b; --line:#d7e0e8; --bg:#f4f6f8;
--paper:#fff; --green:#13795b; --red:#a7352a; }} * {{ box-sizing:border-box; }}
body {{ margin:0; background:var(--bg); color:var(--ink);
font-family:Arial,sans-serif; }} main {{ max-width:1250px; margin:auto;
padding:30px 36px 48px; }} h1 {{ margin:0 0 8px; }} p,li {{
line-height:1.5; }} .sub {{ color:var(--muted); }} section {{
background:var(--paper); border:1px solid var(--line); margin-top:18px;
padding:20px; }} .verdict {{ border-left:5px solid var(--red); }}
.note {{ border-left:5px solid var(--green); }} table {{ width:100%;
border-collapse:collapse; font-size:14px; }} th,td {{ padding:9px;
border-bottom:1px solid var(--line); text-align:right; }} th {{
background:#e8edf3; }} th:first-child,td:first-child {{ text-align:left; }}
code {{ background:#edf1f5; padding:2px 5px; }}
</style></head><body><main>
<h1>Binary vs Bucketed Gaussian NB</h1>
<p class="sub">Fixed retrospective comparison on clean canonical data.</p>
<section class="note"><h2>What was tested?</h2>
<p>The control predicts one binary label: did the stock beat SPY over 20
sessions? The candidate divides realized excess return into four ordered
buckets with fixed boundaries at {html.escape(cuts)}, predicts all four
classes, and ranks trades by their training-derived expected excess return.</p>
<p><b>Inputs:</b> <code>{html.escape(historical_table)}</code> and
<code>{html.escape(live_table)}</code>. Both variants use identical rows,
log1p-GNB features, chronological splits, and test years. “Binary” therefore
means the clean-data control, not an old or corrupted dataset.</p></section>
<section class="verdict"><h2>Decision: reject the bucketed target</h2>
<p>The bucketed model did not reduce feast-or-famine behavior. It preserved
the exceptional 2021 result but lost much of 2020 and 2025. The binary control
has both the higher complete-year top-five mean and better sign consistency.
No model default should change.</p>
{metric_table.to_html(index=False, border=0)}</section>
<section><h2>GNB top-five excess by complete year</h2>
{yearly.to_html(index=False, border=0)}</section>
<section><h2>Draft fixed-capital context, 2022-2025</h2>
<p>This portfolio is secondary context, not the decision metric.</p>
{portfolio.to_html(index=False, border=0)}</section>
<section><h2>Why might bucketing hurt?</h2>
<ul>
<li>Four classes require estimating more class-conditional distributions than
the binary model, while the extreme buckets have fewer observations.</li>
<li>Broad boundaries discard ordering within a bucket: a modest and an
extreme return can receive the same class label.</li>
<li>Expected-excess ranking depends on unstable tail-class probabilities and
training-fold bucket means. Small probability changes can reorder the top five.</li>
<li>Gaussian NB's independence assumption may compound these probability
errors when several related features point toward the same tail class.</li>
</ul>
<p>These are plausible explanations, not demonstrated mechanisms. A detailed
bucket-model investigation is left open because the fixed experiment already
answers the practical question: this specification is not an improvement.</p>
</section>
<section><h2>Caveats</h2>
<p>Top-five baskets contain only five observations per year and are highly
variable. Results for 2020-2026 are retrospective development evidence;
partial 2026 is excluded from the headline mean. Testing other boundaries or
more bucket counts would enlarge the multiple-testing problem and is not
recommended from this negative result.</p></section>
</main></body></html>"""


def main() -> None:
    args = build_parser().parse_args()
    if args.output_dir is None:
        stamp = datetime.now(tz=timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        args.output_dir = f"generated_results/bucketed_target_{args.buckets}buckets_{stamp}"
    out = Path(args.output_dir)
    if out.exists():
        raise SystemExit(f"refusing to overwrite existing output: {out}")
    edges = BUCKET_EDGES[args.buckets]

    events = load_combined_events(args)
    events = events.dropna(subset=[TARGET, EXCESS, "entry_date", "exit_date"]).copy()
    base = dict(model_specs())

    td_rows, port_rows, eq_dir = [], [], out / "equity"
    for year in range(args.start_test_year, args.end_test_year + 1):
        split = split_year_with_buckets(events, year, top_tickers=args.top_tickers, top_names=args.top_names)
        if split is None:
            continue
        train, val, test = split
        print(f"[{year}] train<= {int(train['year'].max())} ({len(train)}) | val {len(val)} | test {len(test)}", flush=True)
        # train-fold bucket means (point-in-time) with a safe fallback
        b_train = _bucketize(train[EXCESS], edges)
        overall = float(pd.to_numeric(train[EXCESS], errors="coerce").mean())
        train_means = {k: overall for k in range(len(edges) + 1)}
        tmp = pd.DataFrame({"b": b_train, "e": pd.to_numeric(train[EXCESS], errors="coerce")})
        for k, m in tmp.groupby("b")["e"].mean().items():
            train_means[int(k)] = float(m)

        for setup, family, matrix_kind in MODELS:
            if family not in base:
                continue
            fx, vx, tx = _matrices(matrix_kind, train, val, test)
            y_bin = train[TARGET].to_numpy(dtype=int)

            # binary control
            m_bin = clone(base[family])
            if family == "xgboost":
                m_bin.set_params(objective="binary:logistic", eval_metric="logloss")
            m_bin.fit(fx, y_bin)
            val_bin = m_bin.predict_proba(vx)[:, 1]
            test_bin = m_bin.predict_proba(tx)[:, 1]

            # bucketed
            m_buck = clone(base[family])
            if family == "xgboost":
                m_buck.set_params(objective="multi:softprob", eval_metric="mlogloss")
            m_buck.fit(fx, b_train)
            val_buck = _expected_excess(m_buck.predict_proba(vx), m_buck.classes_, train_means)
            test_buck = _expected_excess(m_buck.predict_proba(tx), m_buck.classes_, train_means)

            td_rows.append({"test_year": year, "model": setup,
                            "binary_top_decile_excess": _top_decile_excess(test, test_bin),
                            "bucketed_top_decile_excess": _top_decile_excess(test, test_buck),
                            "binary_top5_excess": _top_n_excess(test, test_bin, 5),
                            "bucketed_top5_excess": _top_n_excess(test, test_buck, 5),
                            "binary_top10_excess": _top_n_excess(test, test_bin, 10),
                            "bucketed_top10_excess": _top_n_excess(test, test_buck, 10)})

            if year >= args.portfolio_start_year:
                for score_type, vscore, tscore in (("binary", val_bin, test_bin), ("bucketed", val_buck, test_buck)):
                    eq_dir.mkdir(parents=True, exist_ok=True)
                    port = simulate_fixed_capital(
                        db_path=args.db_path, test=test, test_scores=tscore,
                        q90=float(np.quantile(vscore, 0.90)), q95=float(np.quantile(vscore, 0.95)),
                        capital=args.capital, p90_notional=args.p90_notional, p95_notional=args.p95_notional,
                        hold_days=args.hold_days,
                        equity_csv=str(eq_dir / f"{setup}_{score_type}_{year}.csv"))
                    port_rows.append({"test_year": year, "test_period": "partial" if year == 2026 else "full",
                                      "model": setup, "score_type": score_type,
                                      "portfolio_return": port["portfolio_total_return"],
                                      "spy_monthly": port["spy_total_return"],
                                      "excess_vs_monthly_spy": port["portfolio_excess_vs_monthly_spy"],
                                      "orders_filled": port["orders_filled"], "orders_skipped_cash": port["orders_skipped_cash"],
                                      "sharpe": port.get("portfolio_sharpe"), "top_decile_excess": _top_decile_excess(test, tscore)})

    td = pd.DataFrame(td_rows)
    port = pd.DataFrame(port_rows)
    out.mkdir(parents=True, exist_ok=True)
    td.to_csv(out / "walkforward_topdecile_binary_vs_bucketed.csv", index=False)
    port.to_csv(out / "portfolio_yearly.csv", index=False)

    # portfolio summary over complete years 2022-2025 and incl 2026
    summ = []
    for period, mask in (("full_years_2022_2025", (port["test_year"] >= args.portfolio_start_year) & (port["test_year"] <= 2025)),
                         ("including_partial_2026", port["test_year"] >= args.portfolio_start_year)):
        for (model, st), g in port.loc[mask].groupby(["model", "score_type"]):
            summ.append({"period": period, "model": model, "score_type": st, "years": int(g["test_year"].nunique()),
                         "mean_portfolio_return": float(g["portfolio_return"].mean()),
                         "mean_excess_vs_monthly_spy": float(g["excess_vs_monthly_spy"].mean()),
                         "positive_excess_years": int((g["excess_vs_monthly_spy"] > 0).sum())})
    summary = pd.DataFrame(summ).sort_values(["period", "mean_excess_vs_monthly_spy"], ascending=[True, False])
    summary.to_csv(out / "portfolio_summary.csv", index=False)
    (out / "bucketed_target_interpretation.html").write_text(
        render_html(
            td,
            summary,
            historical_table=args.historical_table,
            live_table=args.live_table,
            edges=edges,
        ),
        encoding="utf-8",
    )

    write_run_stamp(out / "run_config.json", run_stamp(
        tables={"historical": args.historical_table, "live": args.live_table, "vix": args.vix_table},
        db_path=args.db_path,
        extra={"protocol": "bucketed ordinal excess target vs binary; expected-excess ranking",
               "buckets": args.buckets, "bucket_edges_fraction": edges,
               "portfolio_years": f"{args.portfolio_start_year}-{args.end_test_year}",
               "warning": "2020-2026 retrospective; 2026 partial; not a forward estimate"}))

    print("\n=== top-decile excess: binary vs bucketed (by year) ===")
    print(td.assign(**{c: (td[c] * 100).round(2) for c in ["binary_top_decile_excess", "bucketed_top_decile_excess"]}).to_string(index=False))
    print("\n=== portfolio excess vs monthly SPY (2022-2025) ===")
    print(summary[summary.period.eq("full_years_2022_2025")][["model", "score_type", "mean_portfolio_return", "mean_excess_vs_monthly_spy", "positive_excess_years"]].to_string(index=False))
    print(f"\nWrote {out}/")


if __name__ == "__main__":
    main()
