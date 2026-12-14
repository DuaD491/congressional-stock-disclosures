"""Top-N-picks portfolio per model per outer year (companion to
compare_all_models_nested_walkforward.py).

Same canonical inputs and same outer protocol (train each fixed model on all
labeled rows through Y-1, score Y once), but instead of top-decile ranking
metrics it forms a CONCENTRATED portfolio of only the top ``--top-picks`` (default
5) highest-scored events in each test year, equal-weighted. With just 5 positions
there is no capital or clustering constraint, so this isolates top-of-ranking
economic quality. Per (model, year):
  portfolio_return = mean forward_return_20d of the top picks
  portfolio_excess = mean excess_return_20d (= return minus each pick's own SPY window)
  hit_rate         = fraction of picks that beat SPY (label_excess_20d)

Retrospective development years 2020-2026 (2026 partial). Writes only to a new
versioned directory; never overwrites. Fails loudly on missing inputs.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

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
from ml_core.design import build_design_matrices
from ml_core.gnb_features import build_gnb_design_matrices
from ml_core.models import model_specs, score_model

from compare_all_models_nested_walkforward import (
    LOG1P_SETUP,
    RETURN_COL,
    TARGET_COL,
    active_model_names,
    prepare_pair,
)

FORWARD_COL = "forward_return_20d"
BENCH_COL = "benchmark_return_20d"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--db-path", default="data/ptr.db")
    p.add_argument("--historical-table", default=CANONICAL_SAME_CLOSE_TABLES["historical"])
    p.add_argument("--live-table", default=CANONICAL_SAME_CLOSE_TABLES["live"])
    p.add_argument("--vix-table", default=CANONICAL_VIX_TABLE)
    p.add_argument("--active-feature-variant", default=CANONICAL_ACTIVE_FEATURE_VARIANT)
    p.add_argument("--start-test-year", type=int, default=2020)
    p.add_argument("--end-test-year", type=int, default=2025)
    p.add_argument("--top-picks", type=int, default=5)
    p.add_argument("--top-tickers", type=int, default=100)
    p.add_argument("--top-names", type=int, default=50)
    p.add_argument("--output-dir", default=None)
    return p


def _scores_for_setup(setup, fit, evaluation):
    """Fit one setup on ``fit`` and return positional scores for ``evaluation``
    (identical matrices/estimators to the all-models nested driver)."""
    base = dict(model_specs())
    if setup == LOG1P_SETUP:
        fit_x, eval_x, _dup, _n = build_gnb_design_matrices(fit, evaluation, evaluation, variant="log1p")
        model = clone(base["gaussian_nb"])
    else:
        gf, ge, _dup, _n = build_design_matrices(fit, evaluation, evaluation, feature_mode="separate_momentum")
        fit_x, eval_x = gf[:, 1:], ge[:, 1:]
        model = clone(base[setup])
    model.fit(fit_x, fit[TARGET_COL].to_numpy(dtype=int))
    return score_model(model, eval_x)


def top_pick_portfolio(evaluation: pd.DataFrame, scores, *, top_picks: int) -> dict[str, object]:
    """Equal-weight portfolio of the ``top_picks`` highest-scored rows."""
    frame = evaluation.assign(_score=scores)
    picks = frame.sort_values("_score", ascending=False, kind="stable").head(top_picks)
    fwd = pd.to_numeric(picks[FORWARD_COL], errors="coerce")
    exc = pd.to_numeric(picks[RETURN_COL], errors="coerce")
    ben = pd.to_numeric(picks[BENCH_COL], errors="coerce")
    lab = pd.to_numeric(picks[TARGET_COL], errors="coerce")
    return {
        "n_picks": int(len(picks)),
        "portfolio_return": float(fwd.mean()),
        "portfolio_excess": float(exc.mean()),
        "portfolio_spy": float(ben.mean()),
        "hit_rate": float(lab.mean()),
        "mean_pick_score": float(picks["_score"].mean()),
        "tickers": ";".join(str(t) for t in picks["ticker_normalized"].tolist()),
    }


def main() -> None:
    args = build_parser().parse_args()
    if args.output_dir is None:
        stamp = datetime.now(tz=timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        args.output_dir = (f"generated_results/"
                           f"all_models_top{args.top_picks}_portfolio_2020_2026_{stamp}")
    out = Path(args.output_dir)
    if out.exists():
        raise SystemExit(f"refusing to overwrite existing output: {out}")

    events = load_combined_events(args)
    events = events.dropna(subset=[TARGET_COL, RETURN_COL, FORWARD_COL, BENCH_COL]).copy()
    years = events["year"]
    setups = active_model_names()

    rows = []
    for test_year in range(args.start_test_year, args.end_test_year + 1):
        split = prepare_pair(events, fit_mask=years < test_year, eval_mask=years == test_year,
                             top_tickers=args.top_tickers, top_names=args.top_names)
        if split is None:
            continue
        fit, test = split
        print(f"[outer] {test_year}: fit {len(fit)} rows -> score {len(test)}", flush=True)
        for setup in setups:
            scores = _scores_for_setup(setup, fit, test)
            port = top_pick_portfolio(test, scores, top_picks=args.top_picks)
            rows.append({"test_year": int(test_year),
                         "test_period": "partial" if test_year == 2026 else "full",
                         "setup": setup, **port})
    yearly = pd.DataFrame(rows)
    if yearly.empty:
        raise RuntimeError("no top-pick portfolio rows produced")

    # per-model summary over complete years and including partial 2026
    summ = []
    for period, mask in (("full_years_2020_2025", yearly["test_year"] <= 2025),
                         ("including_partial_2026", yearly["test_year"] <= 2026)):
        sub = yearly.loc[mask]
        for setup in setups:
            m = sub.loc[sub["setup"].eq(setup)]
            if m.empty:
                continue
            summ.append({"period": period, "setup": setup, "years": int(m["test_year"].nunique()),
                         "mean_portfolio_return": float(m["portfolio_return"].mean()),
                         "mean_portfolio_excess": float(m["portfolio_excess"].mean()),
                         "median_portfolio_excess": float(m["portfolio_excess"].median()),
                         "positive_excess_years": int((m["portfolio_excess"] > 0).sum()),
                         "mean_hit_rate": float(m["hit_rate"].mean())})
    summary = pd.DataFrame(summ).sort_values(["period", "mean_portfolio_excess"], ascending=[True, False])

    out.mkdir(parents=True)
    yearly.to_csv(out / f"top{args.top_picks}_portfolio_yearly.csv", index=False)
    summary.to_csv(out / f"top{args.top_picks}_portfolio_summary.csv", index=False)
    write_run_stamp(out / "run_config.json", run_stamp(
        tables={"historical": args.historical_table, "live": args.live_table, "vix": args.vix_table},
        db_path=args.db_path,
        extra={"protocol": f"top-{args.top_picks}-picks equal-weight portfolio per model per outer year",
               "top_picks": args.top_picks, "start_test_year": args.start_test_year,
               "end_test_year": args.end_test_year, "outer_fit_rule": "all labeled rows through Y-1",
               "active_feature_variant": args.active_feature_variant,
               "warning": "2020-2026 retrospective; 2026 partial; only the top picks are held"}))

    print(f"\n=== top-{args.top_picks} portfolio EXCESS by model (full years 2020-2025) ===")
    print(summary[summary.period.eq("full_years_2020_2025")][
        ["setup", "mean_portfolio_return", "mean_portfolio_excess", "positive_excess_years", "mean_hit_rate"]
    ].to_string(index=False))
    print(f"\nWrote {out}/")


if __name__ == "__main__":
    main()
