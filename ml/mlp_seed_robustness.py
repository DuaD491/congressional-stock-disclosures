"""MLP seed-robustness on the nested-CV inner-validation folds.

Question: is the focused Shallow MLP's apparent edge on inner-validation
top-decile SPY-excess a real advantage, or a single-seed artifact? The nested
selector fits the MLP at one seed (``random_state=42``). Here we refit the
focused MLP over many seeds on each inner validation fold (train through V-1,
validate on V) and compare the seed distribution against a requested
deterministic GNB setup on the same fold.

If the deterministic GNB sits inside the MLP's seed spread (and the MLP's
seed-mean does not reliably beat it), the MLP's selection win is seed-luck, and
the pre-committed "within noise -> prefer the simpler / deterministic
configuration" rule favors the GNB.

Leakage-clean: inner-validation folds only; the outer test years are never
touched. The split, point-in-time prep, and design matrices are imported from
``nested_walkforward_selection`` so the folds and matrices match that experiment
exactly (no duplicated feature/split logic).

This refits the MLP many times and IS a model run. Validate it on the fast
synthetic test first, then run the real sweep from the repository root and hand
back the printed summary.
"""
import argparse
import html
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from ml_core.datasets import load_combined_events
from ml_core.data_canon import (
    CANONICAL_ACTIVE_FEATURE_VARIANT,
    CANONICAL_SAME_CLOSE_TABLES,
    CANONICAL_VIX_TABLE,
    run_stamp,
    write_run_stamp,
)
from ml_core.metrics import evaluate
from ml_core.models import score_model, shallow_mlp_model

from nested_walkforward_selection import (
    MIN_INNER_FOLDS,
    MIN_INNER_TRAIN_YEARS,
    RETURN_COL,
    TARGET_COL,
    _candidate_model,
    _matrices,
    _prepare,
    feasible_inner_validation_years,
)

MLP_SETUP = "shallow_mlp_focused"
GNB_SETUP = "gaussian_nb_log1p"
EXCESS_KEY = "mean_return_top_decile"
AUC_KEY = "auc"
NESTED_DEFAULT_SEED = 42  # the seed the nested selector uses for the MLP


def _f(value) -> float:
    return float(value) if value is not None else float("nan")


def run_seed_robustness(
    events: pd.DataFrame,
    validation_years: list[int],
    seeds: list[int],
    *,
    top_tickers: int,
    top_names: int,
    gnb_setup: str = GNB_SETUP,
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    """For each inner validation year V: fit the deterministic GNB once
    and the focused MLP once per seed (train through V-1, validate on V).

    Returns (per_seed_rows, per_year_summary, skipped). The MLP design matrix is
    seed-independent, so it is built once per year and reused across seeds.
    """
    years = events["year"]
    per_seed_rows: list[dict] = []
    summary_rows: list[dict] = []
    skipped: list[dict] = []

    for v in validation_years:
        split = _prepare(events, years < v, years == v, top_tickers=top_tickers, top_names=top_names)
        if split is None:
            skipped.append({"validation_year": int(v), "reason": "empty train or validation split"})
            continue
        fit_frame, val_frame = split
        y = fit_frame[TARGET_COL].to_numpy(dtype=int)

        # Deterministic GNB (one fit).
        gnb_fit_x, gnb_val_x, _ = _matrices(gnb_setup, fit_frame, val_frame)
        gnb = _candidate_model(gnb_setup)
        gnb.fit(gnb_fit_x, y)
        gnb_m = evaluate(val_frame, score_model(gnb, gnb_val_x), target_col=TARGET_COL, return_col=RETURN_COL)
        gnb_excess = gnb_m[EXCESS_KEY]
        gnb_auc = gnb_m[AUC_KEY]

        # Focused MLP across seeds (matrix built once; seed-independent).
        mlp_fit_x, mlp_val_x, _ = _matrices(MLP_SETUP, fit_frame, val_frame)
        mlp_excess: list[float] = []
        mlp_auc: list[float] = []
        for seed in seeds:
            model = shallow_mlp_model()
            model.set_params(random_state=int(seed))
            model.fit(mlp_fit_x, y)
            m = evaluate(val_frame, score_model(model, mlp_val_x), target_col=TARGET_COL, return_col=RETURN_COL)
            mlp_excess.append(_f(m[EXCESS_KEY]))
            mlp_auc.append(_f(m[AUC_KEY]))
            per_seed_rows.append(
                {
                    "validation_year": int(v),
                    "seed": int(seed),
                    "is_nested_default_seed": int(seed) == NESTED_DEFAULT_SEED,
                    "mlp_top_decile_excess": _f(m[EXCESS_KEY]),
                    "mlp_auc": _f(m[AUC_KEY]),
                    "gnb_top_decile_excess": _f(gnb_excess),
                    "gnb_auc": _f(gnb_auc),
                }
            )

        ex = np.array([x for x in mlp_excess if not np.isnan(x)], dtype=float)
        gnb_ex = _f(gnb_excess)
        summary_rows.append(
            {
                "validation_year": int(v),
                "n_seeds": int(ex.size),
                "gnb_top_decile_excess": gnb_ex,
                "mlp_excess_mean": float(ex.mean()) if ex.size else float("nan"),
                "mlp_excess_std": float(ex.std(ddof=1)) if ex.size > 1 else float("nan"),
                "mlp_excess_min": float(ex.min()) if ex.size else float("nan"),
                "mlp_excess_max": float(ex.max()) if ex.size else float("nan"),
                "mlp_beats_gnb_seed_share": float(np.mean(ex > gnb_ex)) if ex.size else float("nan"),
                "mlp_seed_mean_beats_gnb": bool(ex.mean() > gnb_ex) if ex.size else False,
                "gnb_within_mlp_seed_range": bool(ex.min() <= gnb_ex <= ex.max()) if ex.size else False,
                "gnb_auc": _f(gnb_auc),
                "mlp_auc_mean": float(np.nanmean(mlp_auc)) if mlp_auc else float("nan"),
            }
        )

    return pd.DataFrame(per_seed_rows), pd.DataFrame(summary_rows), skipped


def build_html(
    summary: pd.DataFrame,
    seeds: list[int],
    skipped: list[dict],
    *,
    gnb_setup: str = GNB_SETUP,
) -> str:
    rows = [
        "<tr><th>val year</th><th>GNB excess</th><th>MLP mean</th><th>MLP min</th>"
        "<th>MLP max</th><th>MLP std</th><th>MLP beats GNB (seed share)</th>"
        "<th>GNB inside MLP range?</th></tr>"
    ]
    for r in summary.itertuples(index=False):
        rows.append(
            "<tr>"
            f"<td>{int(r.validation_year)}</td>"
            f"<td>{r.gnb_top_decile_excess:+.4f}</td>"
            f"<td>{r.mlp_excess_mean:+.4f}</td>"
            f"<td>{r.mlp_excess_min:+.4f}</td>"
            f"<td>{r.mlp_excess_max:+.4f}</td>"
            f"<td>{r.mlp_excess_std:.4f}</td>"
            f"<td>{r.mlp_beats_gnb_seed_share:.2f}</td>"
            f"<td>{'yes' if r.gnb_within_mlp_seed_range else 'no'}</td>"
            "</tr>"
        )
    n_years = len(summary)
    seed_mean_wins = int(summary["mlp_seed_mean_beats_gnb"].sum()) if n_years else 0
    gnb_inside = int(summary["gnb_within_mlp_seed_range"].sum()) if n_years else 0
    return (
        "<html><body>"
        "<h1>Focused MLP seed robustness vs deterministic GNB</h1>"
        f"<p><b>GNB setup:</b> {html.escape(gnb_setup)}.</p>"
        "<p><b>Target:</b> top-decile SPY-excess return over 20 trading days, on "
        "the nested-CV inner-validation folds (train through V-1, validate on V). "
        "Outer test years are NOT used, so this is leakage-clean.</p>"
        f"<p><b>Seeds:</b> {html.escape(str(seeds))} (seed {NESTED_DEFAULT_SEED} is "
        "the one the nested selector uses).</p>"
        "<p><b>Read as:</b> if the GNB value falls inside the MLP's seed range and "
        "the MLP's seed-mean does not reliably beat GNB, the MLP's nested "
        "selection win is seed-luck, and the deterministic GNB is the more "
        "defensible choice.</p>"
        f"<p><b>Overall:</b> MLP seed-mean beats GNB in {seed_mean_wins}/{n_years} "
        f"years; GNB falls inside the MLP seed range in {gnb_inside}/{n_years} "
        "years.</p>"
        "<p><b>Caveats:</b> few yearly observations; final year may be partial; "
        "20-day windows overlap within a year; this is retrospective development "
        "data, not an untouched holdout.</p>"
        "<table border='1' cellspacing='0' cellpadding='4'>" + "".join(rows) + "</table>"
        "</body></html>"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Focused-MLP seed robustness on nested inner folds.")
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
    parser.add_argument("--min-inner-folds", type=int, default=MIN_INNER_FOLDS)
    parser.add_argument("--min-inner-train-years", type=int, default=MIN_INNER_TRAIN_YEARS)
    parser.add_argument("--n-seeds", type=int, default=10, help="MLP seeds 0..n-1 (seed 42 is always added).")
    parser.add_argument("--top-tickers", type=int, default=100)
    parser.add_argument("--top-names", type=int, default=50)
    parser.add_argument(
        "--gnb-setup",
        default=GNB_SETUP,
        choices=("gaussian_nb", "gaussian_nb_log1p"),
    )
    parser.add_argument(
        "--output-dir",
        default="generated_results/mlp_seed_robustness_2020_2025",
    )
    return parser


def resolve_seeds(n_seeds: int) -> list[int]:
    return sorted(set(range(n_seeds)) | {NESTED_DEFAULT_SEED})


def validation_years_for_outer_range(
    event_years: np.ndarray,
    *,
    start_test_year: int,
    end_test_year: int,
    min_inner_folds: int,
    min_train_years: int,
) -> list[int]:
    """Inner validation years used by at least one feasible outer year."""
    validation_years: set[int] = set()
    for outer_year in range(start_test_year, end_test_year + 1):
        feasible = feasible_inner_validation_years(
            event_years,
            outer_year,
            min_train_years=min_train_years,
        )
        if len(feasible) >= min_inner_folds:
            validation_years.update(int(year) for year in feasible)
    return sorted(validation_years)


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.end_test_year < args.start_test_year:
        raise SystemExit("end test year must not be earlier than start test year")
    out = Path(args.output_dir)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"refusing to overwrite non-empty result directory: {out}")
    out.mkdir(parents=True, exist_ok=True)

    events = load_combined_events(
        SimpleNamespace(
            db_path=args.db_path,
            historical_table=args.historical_table,
            live_table=args.live_table,
            vix_table=args.vix_table,
            active_feature_variant=args.active_feature_variant,
        )
    )
    if "year" not in events.columns:
        events = events.copy()
        events["year"] = pd.to_datetime(events["filed_date"]).dt.year

    validation_years = validation_years_for_outer_range(
        events["year"].unique(),
        start_test_year=args.start_test_year,
        end_test_year=args.end_test_year,
        min_inner_folds=args.min_inner_folds,
        min_train_years=args.min_inner_train_years,
    )
    if not validation_years:
        raise SystemExit("no feasible inner validation years for the requested outer range")
    seeds = resolve_seeds(args.n_seeds)

    per_seed, summary, skipped = run_seed_robustness(
        events,
        validation_years,
        seeds,
        top_tickers=args.top_tickers,
        top_names=args.top_names,
        gnb_setup=args.gnb_setup,
    )

    per_seed_csv = out / "mlp_seed_robustness_per_seed.csv"
    summary_csv = out / "mlp_seed_robustness_summary.csv"
    html_path = out / "mlp_seed_robustness.html"
    per_seed.to_csv(per_seed_csv, index=False)
    summary.to_csv(summary_csv, index=False)
    html_path.write_text(
        build_html(summary, seeds, skipped, gnb_setup=args.gnb_setup),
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
                "active_feature_variant": args.active_feature_variant,
                "start_test_year": args.start_test_year,
                "end_test_year": args.end_test_year,
                "validation_years": validation_years,
                "seeds": seeds,
                "gnb_setup": args.gnb_setup,
            },
        ),
    )

    n_years = len(summary)
    print(
        json.dumps(
            {
                "validation_years": [int(v) for v in validation_years],
                "seeds": seeds,
                "n_years": n_years,
                "mlp_seed_mean_beats_gnb_years": int(summary["mlp_seed_mean_beats_gnb"].sum()) if n_years else 0,
                "gnb_within_mlp_seed_range_years": int(summary["gnb_within_mlp_seed_range"].sum()) if n_years else 0,
                "skipped": skipped,
                "per_seed_csv": str(per_seed_csv),
                "summary_csv": str(summary_csv),
                "html": str(html_path),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
