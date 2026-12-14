"""Duplicate cluster bootstrap uncertainty for a fixed GNB selection metric.

This fourth version reports only the valid duplicate cluster design. The
earlier moving block implementation did not preserve sample size or empirical
time weighting, so its intervals are not generated or used here. The old
``moving_block_ci`` helper remains only to reproduce and test the superseded
diagnostic.

Pre-registered design (constants fixed before viewing results):

- Data: canonical same close tables joined to the canonical next close tables
  on the matched intersection, with the same coverage and shift invariants as
  the matched entry timing comparison. Violations abort.
- Returns under test: NEXT CLOSE windows (first close strictly after the
  filing date), i.e. the fills a real trader gets; same-close-window returns
  are reported beside as the ranking-metric variant. Selection rules: (a)
  research rule, within-test-year q90; (b) deployable rule,
  validation-derived q90 threshold.
- Resampling unit A (primary): politician+ticker+filed-date clusters.
- Estimands: per year intervals and a pooled equal year interval over the full
  years 2020 to 2025. Each resample averages the six bootstrapped yearly means,
  which matches the thesis estimand.
- Primary GNB variant: selected explicitly with ``--primary-variant``. The
  default remains ``log1p`` only for backward compatibility with prior runs.
- Paired baseline-vs-log1p: stratified full-test-set cluster bootstrap with
  fixed pick flags, reported for 2020 to 2025 and with 2025 excluded.
- 2,000 resamples, seed 17, percentile 2.5/97.5 intervals.
- INTERPRETATION BOUNDARY (registered): all intervals are CONDITIONAL on the
  retrospectively developed model, features, and fixed selections. They
  quantify realized-return resampling uncertainty only - not training,
  feature-search, or model-selection uncertainty.

Run:  PYTHONPATH=ml .venv/bin/python ml/uncertainty_bootstrap.py
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.naive_bayes import GaussianNB

from compare_entry_timing_matched import (
    check_matched_coverage,
    check_shift_invariant,
    matched_intersection,
)
from ml_core.datasets import load_combined_events, split_year_with_buckets
from ml_core.data_canon import (
    CANONICAL_ACTIVE_FEATURE_VARIANT,
    CANONICAL_NEXT_CLOSE_TABLES,
    CANONICAL_SAME_CLOSE_TABLES,
    CANONICAL_VIX_TABLE,
)
from ml_core.gnb_features import build_gnb_design_matrices
from ml_core.models import score_model

TARGET_COL = "label_excess_20d"
RETURN_COL = "excess_return_20d"
KEYS = ["row_source", "source_purchase_id"]
CLUSTER_KEYS = ["name", "ticker_normalized", "filed_date"]
N_BOOT = 2000
SEED = 17
CI = (2.5, 97.5)
BLOCK_DAYS = 28


def cluster_bootstrap_ci(
    values: np.ndarray,
    cluster_ids: np.ndarray,
    *,
    n_boot: int = N_BOOT,
    seed: int = SEED,
) -> tuple[float, float, int]:
    """Percentile CI of the mean, resampling whole clusters with replacement."""
    frame = pd.DataFrame({"v": values, "c": cluster_ids})
    groups = [g["v"].to_numpy() for _, g in frame.groupby("c", sort=False)]
    rng = np.random.default_rng(seed)
    n = len(groups)
    means = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        means[b] = float(np.concatenate([groups[i] for i in idx]).mean())
    lo, hi = np.percentile(means, CI)
    return float(lo), float(hi), n


def moving_block_ci(
    values: np.ndarray,
    entry_dates: np.ndarray,
    *,
    block_days: int = BLOCK_DAYS,
    n_boot: int = N_BOOT,
    seed: int = SEED,
) -> tuple[float, float, int]:
    """Moving-block bootstrap over entry time (coarse overlap sensitivity).

    Blocks are ``block_days`` calendar-day windows whose starts are drawn
    uniformly from the year's entry-date span; ceil(span/block) blocks are
    drawn per resample and their picks concatenated. Blocks overlap across
    draws (moving blocks), unlike fixed calendar-month bins. Returns
    (lo, hi, n_effective_blocks)."""
    dates = pd.to_datetime(pd.Series(entry_dates)).to_numpy(dtype="datetime64[D]")
    start, end = dates.min(), dates.max()
    span = max(int((end - start).astype(int)) + 1, 1)
    n_blocks = max(int(np.ceil(span / block_days)), 1)
    if n_blocks < 3:
        # A one- or two-block span produces a near-degenerate interval
        # (observed on partial 2026 in v2); report no interval instead.
        return float("nan"), float("nan"), n_blocks
    rng = np.random.default_rng(seed)
    day_offsets = (dates - start).astype(int)
    max_start = max(span - block_days, 0)
    means = np.empty(n_boot)
    for b in range(n_boot):
        starts = rng.integers(0, max_start + 1, n_blocks)
        picks = np.concatenate([
            values[(day_offsets >= s) & (day_offsets < s + block_days)]
            for s in starts
        ]) if len(values) else np.array([])
        means[b] = float(picks.mean()) if len(picks) else np.nan
    lo, hi = np.nanpercentile(means, CI)
    return float(lo), float(hi), n_blocks


def equal_year_pooled_ci(
    year_samples: list[tuple[np.ndarray, np.ndarray]],
    *,
    n_boot: int = N_BOOT,
    seed: int = SEED,
) -> tuple[float, float]:
    """CI of the equal-year mean: each resample cluster-bootstraps every year
    independently and averages the yearly means (the headline estimand)."""
    rng = np.random.default_rng(seed)
    prepared = []
    for values, cluster_ids in year_samples:
        frame = pd.DataFrame({"v": values, "c": cluster_ids})
        prepared.append([g["v"].to_numpy() for _, g in frame.groupby("c", sort=False)])
    means = np.empty(n_boot)
    for b in range(n_boot):
        yearly = []
        for groups in prepared:
            idx = rng.integers(0, len(groups), len(groups))
            yearly.append(float(np.concatenate([groups[i] for i in idx]).mean()))
        means[b] = float(np.mean(yearly))
    lo, hi = np.percentile(means, CI)
    return float(lo), float(hi)


def paired_diff_bootstrap(
    year_data: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    *,
    n_boot: int = N_BOOT,
    seed: int = SEED,
) -> tuple[float, float]:
    """CI of the equal-year paired top-decile difference (log1p - baseline).

    Stratified cluster bootstrap of each year's FULL test set with fixed pick
    flags, preserving the pairing through shared rows."""
    rng = np.random.default_rng(seed)
    prepared = []
    for values, cluster_ids, base_mask, log_mask in year_data:
        frame = pd.DataFrame(
            {"v": values, "c": cluster_ids, "b": base_mask, "l": log_mask})
        prepared.append([
            (g["v"].to_numpy(), g["b"].to_numpy(), g["l"].to_numpy())
            for _, g in frame.groupby("c", sort=False)
        ])
    diffs = np.empty(n_boot)
    for b in range(n_boot):
        year_diffs = []
        for groups in prepared:
            idx = rng.integers(0, len(groups), len(groups))
            v = np.concatenate([groups[i][0] for i in idx])
            bm = np.concatenate([groups[i][1] for i in idx])
            lm = np.concatenate([groups[i][2] for i in idx])
            if bm.any() and lm.any():
                year_diffs.append(float(v[lm].mean() - v[bm].mean()))
        diffs[b] = float(np.mean(year_diffs)) if year_diffs else np.nan
    lo, hi = np.nanpercentile(diffs, CI)
    return float(lo), float(hi)


def paired_summary(per_year: pd.DataFrame, label: str, years: list[int]) -> dict:
    sub = per_year[per_year["test_year"].isin(years)]
    diffs = sub["log1p_excess"] - sub["baseline_excess"]
    wins = int((diffs > 0).sum())
    n = len(diffs)
    p = float(stats.binomtest(wins, n, 0.5).pvalue) if n else float("nan")
    return {
        "subset": label, "years": n, "log1p_wins": wins,
        "mean_paired_diff": float(diffs.mean()) if n else float("nan"),
        "binomial_p_unadjusted": p,
    }


def top_mask(scores: np.ndarray) -> np.ndarray:
    return scores >= np.quantile(scores, 0.9)


def validation_threshold_mask(
    validation_scores: np.ndarray, test_scores: np.ndarray, *, quantile: float = 0.9
) -> np.ndarray:
    """Deployable selection: threshold known BEFORE the test year starts —
    the q90 of the validation year's scores, applied to test scores. The
    selected share may differ from exactly 10%."""
    return test_scores >= np.quantile(validation_scores, quantile)


def _scores(
    train: pd.DataFrame, validation: pd.DataFrame, test: pd.DataFrame, variant: str
) -> tuple[np.ndarray, np.ndarray]:
    train_x, val_x, test_x, _ = build_gnb_design_matrices(
        train, validation, test, variant=variant)
    model = GaussianNB().fit(train_x, train[TARGET_COL].to_numpy(dtype=int))
    return score_model(model, val_x), score_model(model, test_x)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db-path", default="data/ptr.db")
    parser.add_argument(
        "--historical-table-same",
        default=CANONICAL_SAME_CLOSE_TABLES["historical"],
    )
    parser.add_argument(
        "--live-table-same",
        default=CANONICAL_SAME_CLOSE_TABLES["live"],
    )
    parser.add_argument(
        "--historical-table-next",
        default=CANONICAL_NEXT_CLOSE_TABLES["historical"],
    )
    parser.add_argument(
        "--live-table-next",
        default=CANONICAL_NEXT_CLOSE_TABLES["live"],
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
    parser.add_argument(
        "--primary-variant",
        choices=("baseline", "log1p"),
        default="baseline",
        help="GNB matrix used for the absolute uncertainty intervals",
    )
    parser.add_argument("--min-matched-share", type=float, default=0.90)
    parser.add_argument(
        "--output-dir",
        default="generated_results/uncertainty_2020_2025_v4",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.end_test_year < args.start_test_year:
        raise SystemExit("end test year must not be earlier than start test year")
    included_years = tuple(range(args.start_test_year, args.end_test_year + 1))
    period_label = f"{args.start_test_year} to {args.end_test_year}"

    out = Path(args.output_dir)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"refusing to overwrite non-empty result directory: {out}")
    out.mkdir(parents=True, exist_ok=True)

    same = load_combined_events(SimpleNamespace(
        db_path=args.db_path, historical_table=args.historical_table_same,
        live_table=args.live_table_same, vix_table=args.vix_table,
        active_feature_variant=args.active_feature_variant))
    nxt = load_combined_events(SimpleNamespace(
        db_path=args.db_path, historical_table=args.historical_table_next,
        live_table=args.live_table_next, vix_table=args.vix_table,
        active_feature_variant=args.active_feature_variant))
    matched = matched_intersection(same, nxt)
    check_matched_coverage(same, matched, min_share=args.min_matched_share)
    check_shift_invariant(matched)
    matched_keys = set(matched[KEYS].apply(tuple, axis=1))
    same_m = same[same[KEYS].apply(tuple, axis=1).isin(matched_keys)].copy()
    next_returns = pd.Series(
        pd.to_numeric(
            nxt.set_index(nxt[KEYS].apply(tuple, axis=1))[RETURN_COL],
            errors="coerce"),
        )

    ci_rows, year_rows, paired_year_data = [], [], []
    rule_samples: dict[str, dict[int, tuple[np.ndarray, np.ndarray]]] = {
        "research_q90_test_year": {}, "deployable_q90_validation": {}}
    for year in included_years:
        split = split_year_with_buckets(
            same_m, year, top_tickers=args.top_tickers, top_names=args.top_names)
        if split is None:
            continue
        train, validation, test = split
        test = test.reset_index(drop=True)
        scores = {v: _scores(train, validation, test, v)
                  for v in ("baseline", "log1p")}
        ids = test[KEYS].apply(tuple, axis=1)
        next_ret = next_returns.reindex(ids).to_numpy(dtype=float)
        if np.isnan(next_ret).any():
            raise SystemExit(f"{year}: matched rows missing next-close returns")

        val_primary, test_primary = scores[args.primary_variant]
        masks = {
            "research_q90_test_year": top_mask(test_primary),
            "deployable_q90_validation": validation_threshold_mask(
                val_primary,
                test_primary,
            ),
        }
        for rule, mask in masks.items():
            vals_next = next_ret[mask]
            if len(vals_next) == 0:
                raise SystemExit(f"{year}: {rule} selected no test rows")
            vals_same = pd.to_numeric(
                test.loc[mask, RETURN_COL], errors="coerce").to_numpy(dtype=float)
            picks = test[mask]
            clusters = picks[CLUSTER_KEYS].astype(str).agg("|".join, axis=1).to_numpy()
            c_lo, c_hi, n_c = cluster_bootstrap_ci(vals_next, clusters)
            ci_rows.append({
                "model_variant": args.primary_variant,
                "selection_rule": rule,
                "test_year": year,
                "picks": int(len(vals_next)),
                "mean_nextclose_excess": float(vals_next.mean()),
                "std_nextclose_excess": float(vals_next.std(ddof=1)),
                "mean_sameclose_excess": float(np.nanmean(vals_same)),
                "cluster_ci_lo": c_lo, "cluster_ci_hi": c_hi, "n_clusters": n_c,
            })
            rule_samples[rule][year] = (vals_next, clusters)

        val_b, test_b = scores["baseline"]
        base_mask = top_mask(test_b)
        _val_l, test_l = scores["log1p"]
        log1p_mask = top_mask(test_l)
        year_rows.append({
            "test_year": year,
            "baseline_excess": float(next_ret[base_mask].mean()),
            "log1p_excess": float(next_ret[log1p_mask].mean()),
            "score_spearman": float(stats.spearmanr(test_b, test_l).statistic),
            "top_decile_jaccard": float(
                len(set(np.flatnonzero(base_mask)) & set(np.flatnonzero(log1p_mask)))
                / len(set(np.flatnonzero(base_mask)) | set(np.flatnonzero(log1p_mask)))),
        })
        paired_year_data.append((
            next_ret,
            test[CLUSTER_KEYS].astype(str).agg("|".join, axis=1).to_numpy(),
            base_mask, log1p_mask, year,
        ))

    ci = pd.DataFrame(ci_rows)
    per_year = pd.DataFrame(year_rows)
    missing_years = sorted(set(included_years) - set(per_year["test_year"]))
    if missing_years:
        raise SystemExit(f"missing requested test years: {missing_years}")

    pooled_rows = []
    for rule, samples in rule_samples.items():
        for scope, years in (
            (f"full years {period_label}", list(included_years)),
            (
                f"full years {period_label} excluding 2025",
                [y for y in included_years if y != 2025],
            ),
        ):
            data = [samples[y] for y in years]
            lo, hi = equal_year_pooled_ci(data)
            mean = float(np.mean([v.mean() for v, _ in data]))
            pooled_rows.append({
                "selection_rule": rule, "scope": scope,
                "equal_year_mean_nextclose": mean,
                "cluster_ci_lo": lo, "cluster_ci_hi": hi,
            })
    pooled_row = pd.DataFrame(pooled_rows)
    research_full = ci[ci["selection_rule"] == "research_q90_test_year"]
    yearly_means = research_full["mean_nextclose_excess"].to_numpy()
    t = float(yearly_means.mean() / (yearly_means.std(ddof=1) / np.sqrt(len(yearly_means))))
    pooled_row.attrs["naive_yearly_t_unadjusted"] = t

    subsets = {
        f"full years {period_label}": list(included_years),
        f"full years {period_label} excluding 2025": [
            y for y in included_years if y != 2025
        ],
    }
    robust_rows = []
    for label, years in subsets.items():
        data = [(v, c, b, l) for v, c, b, l, y in paired_year_data if y in years]
        lo, hi = paired_diff_bootstrap(data)
        robust_rows.append({
            **paired_summary(per_year, label, years),
            "paired_diff_cluster_ci": f"[{lo:.4f}, {hi:.4f}]",
        })
    robust = pd.DataFrame(robust_rows)

    ci.to_csv(out / "bootstrap_ci_per_year.csv", index=False)
    pooled_row.to_csv(out / "bootstrap_ci_pooled_equal_year.csv", index=False)
    per_year.to_csv(out / "baseline_vs_log1p_per_year.csv", index=False)
    robust.to_csv(out / "baseline_vs_log1p_robustness.csv", index=False)
    (out / "run_config.json").write_text(json.dumps(
        {**vars(args), "n_boot": N_BOOT, "seed": SEED, "ci": CI,
         "cluster_keys": CLUSTER_KEYS}, indent=2))

    from ml_core.data_canon import run_stamp, write_run_stamp

    write_run_stamp(out / "run_config.json", run_stamp(
        tables={
            "historical_same": args.historical_table_same,
            "live_same": args.live_table_same,
            "historical_next": args.historical_table_next,
            "live_next": args.live_table_next,
            "vix": args.vix_table,
        },
        db_path=args.db_path,
        extra={"n_boot": N_BOOT, "seed": SEED, "ci": CI,
               "cluster_keys": CLUSTER_KEYS,
               "start_test_year": args.start_test_year,
               "end_test_year": args.end_test_year,
               "active_feature_variant": args.active_feature_variant,
               "primary_variant": args.primary_variant,
               "naive_yearly_t_unadjusted": pooled_row.attrs["naive_yearly_t_unadjusted"]},
    ))

    html = f"""<html><head><title>Uncertainty bootstrap, {period_label}</title></head><body>
<h1>Conditional bootstrap uncertainty for next close returns</h1>
<p><b>Period:</b> full test years {period_label}. <b>Under test:</b> same close
GNB ranking with the <code>{args.primary_variant}</code> matrix on the canonical
matched House and Senate tables. Returns are
measured on next close windows. Coverage and timing checks abort on a mismatch.
Two selection rules are shown. The <b>research rule</b> selects the highest
scoring ten percent inside each test year. This threshold is known only after
the year ends, so it measures ranking quality rather than a deployable rule.
The <b>validation rule</b> uses the score threshold from year Y minus one,
which is known before test year Y starts.
{N_BOOT} resamples, seed {SEED}.
<b>Interpretation boundary:</b> all intervals are conditional on the
retrospectively developed model, features, and fixed selections. They measure
realized return uncertainty. They do not include uncertainty from training,
feature search, or model search.</p>
<h2>Intervals by year and selection rule</h2>
{ci.to_html(index=False)}
<p><b>Dependence limit:</b> duplicate disclosures with the same politician,
ticker, and filing date stay together in each resample. The method does not
correct dependence between different events whose twenty session windows
overlap. The superseded moving block interval is not generated here.</p>
<h2>Pooled equal year intervals</h2>
{pooled_row.to_html(index=False)}
<p><b>Naive t warning:</b> the yearly t statistic
({pooled_row.attrs['naive_yearly_t_unadjusted']:.2f}, research rule) assumes
independent years and a design frozen in advance; neither holds. Unadjusted;
completeness only.</p>
<h2>Baseline versus log1p, paired subsets</h2>
{per_year.to_html(index=False)}{robust.to_html(index=False)}
<p>Sign counts over six paired years have little power. Binomial p values are
unadjusted. Input tables and the database fingerprint are recorded in
run_config.json.</p>
</body></html>"""
    (out / "uncertainty_bootstrap.html").write_text(html, encoding="utf-8")

    print(ci.to_string(index=False))
    print(pooled_row.to_string(index=False))
    print(robust.to_string(index=False))
    print(f"wrote {out}/")


if __name__ == "__main__":
    main()
