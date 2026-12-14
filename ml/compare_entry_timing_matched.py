"""Entry-timing comparison on the matched event intersection.

An earlier exploratory sensitivity used stale same-close inputs and different
row sets across its two arms. It is excluded from the submitted evidence. This
driver implements the corrected protocol on the frozen canonical inputs:

1. The default same-close and next-close arms read the frozen canonical tables
   already present in ``data/ptr.db``. This comparison does not rebuild them.
   Any experimental rebuild must use a copy of the database and distinct
   scratch table/view names; never target the canonical tables in the submitted
   database.

2. HARD invariant check per matched event: the next-close entry is either
   identical (filing on a non-trading day) or later with the same-close entry
   exactly on the filing date. Any violation aborts the run (it indicates a
   snapshot mismatch).
3. Both arms train and evaluate on the IDENTICAL matched intersection.
4. Requested years through 2025 are treated as complete; later years are reported separately.
5. Decomposition per year (log1p arm): (a) same-arm picks repriced on
   next-close windows (pure execution effect), (b) retrained next-close model
   (full-world effect), (c) top-decile membership Jaccard overlap.
6. Signed and absolute changes are reported separately.

Run:  PYTHONPATH=ml .venv/bin/python ml/compare_entry_timing_matched.py
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.naive_bayes import GaussianNB

from ml_core.datasets import load_combined_events, split_year_with_buckets
from ml_core.gnb_features import build_gnb_design_matrices
from ml_core.metrics import evaluate
from ml_core.models import score_model

TARGET_COL = "label_excess_20d"
RETURN_COL = "excess_return_20d"
KEYS = ["row_source", "source_purchase_id"]
FULL_YEARS = (2022, 2023, 2024, 2025)


def matched_intersection(same: pd.DataFrame, nxt: pd.DataFrame) -> pd.DataFrame:
    """Inner-join of labeled rows; one row per event with both arms' fields."""
    cols = KEYS + ["filed_date", "year", "entry_date", TARGET_COL, RETURN_COL]
    a = same[cols].dropna(subset=[TARGET_COL, RETURN_COL])
    b = nxt[cols].dropna(subset=[TARGET_COL, RETURN_COL])
    return a.merge(b, on=KEYS, suffixes=("_same", "_next"))


def check_matched_coverage(
    same: pd.DataFrame,
    matched: pd.DataFrame,
    *,
    min_share: float = 0.90,
) -> pd.DataFrame:
    """Fail loudly if a block of labeled same-close rows has no next-close
    counterpart (e.g. a chamber missing from a per-chamber rebuild). The first
    version of this comparison silently dropped Senate live rows; coverage is
    now asserted per row_source instead of being absorbed by the intersection."""
    labeled = same.dropna(subset=[TARGET_COL, RETURN_COL])
    matched_keys = set(matched[KEYS].apply(tuple, axis=1))
    rows = []
    for source, grp in labeled.groupby("row_source"):
        keys = grp[KEYS].apply(tuple, axis=1)
        share = float(keys.isin(matched_keys).mean())
        rows.append({"row_source": source, "labeled_rows": int(len(grp)),
                     "matched_share": share})
    coverage = pd.DataFrame(rows)
    low = coverage[coverage["matched_share"] < min_share]
    if not low.empty:
        raise SystemExit(
            "matched coverage below threshold - a block of events is missing "
            "from the next-close tables (per-chamber rebuild incomplete?):\n"
            f"{coverage.to_string(index=False)}"
        )
    return coverage


def check_shift_invariant(matched: pd.DataFrame, *, max_violations: int = 0) -> pd.DataFrame:
    """Each matched event: identical entries, or a later next-close entry with
    the same-close entry exactly on the filing date. Violations indicate the
    two arms were built from different price-cache states -> abort."""
    same_e = matched["entry_date_same"].astype(str)
    next_e = matched["entry_date_next"].astype(str)
    filed = matched["filed_date_same"].astype(str)
    equal = same_e == next_e
    shifted_ok = (next_e > same_e) & (same_e == filed)
    violations = matched[~(equal | shifted_ok)]
    if len(violations) > max_violations:
        examples = violations[
            ["row_source", "source_purchase_id", "filed_date_same",
             "entry_date_same", "entry_date_next"]
        ].head(10)
        raise SystemExit(
            f"shift invariant violated for {len(violations)} matched events - "
            "the two arms are not from the same price snapshot; rebuild both "
            f"fresh. Examples:\n{examples.to_string(index=False)}"
        )
    return violations


def top_decile_mask(scores: np.ndarray) -> np.ndarray:
    """Identical selection rule to ml_core.metrics.mean_return_top_quantile."""
    return scores >= np.quantile(scores, 0.9)


def _fit_scores(train: pd.DataFrame, test: pd.DataFrame, variant: str) -> np.ndarray:
    train_x, _val_x, test_x, _ = build_gnb_design_matrices(train, test, test, variant=variant)
    model = GaussianNB().fit(train_x, train[TARGET_COL].to_numpy(dtype=int))
    return score_model(model, test_x)


def decompose_year(
    same_test: pd.DataFrame,
    next_test: pd.DataFrame,
    same_scores: np.ndarray,
    next_scores: np.ndarray,
) -> dict[str, float]:
    """Execution vs full-world decomposition for one test year (log1p arm).

    ``same_test``/``next_test`` must cover the identical events (matched ids).
    """
    same_ids = same_test[KEYS].apply(tuple, axis=1)
    next_ids = next_test[KEYS].apply(tuple, axis=1)
    next_returns = pd.Series(
        pd.to_numeric(next_test[RETURN_COL], errors="coerce").to_numpy(), index=next_ids
    )

    same_mask = top_decile_mask(same_scores)
    next_mask = top_decile_mask(next_scores)
    same_picks = set(same_ids[same_mask])
    next_picks = set(next_ids[next_mask])

    same_pick_excess = float(pd.to_numeric(
        same_test.loc[same_mask.tolist(), RETURN_COL], errors="coerce").mean())
    repriced = float(next_returns.loc[next_returns.index.isin(same_picks)].mean())
    retrained = float(next_returns.loc[next_returns.index.isin(next_picks)].mean())
    union = same_picks | next_picks
    return {
        "same_picks_same_windows": same_pick_excess,
        "same_picks_next_windows": repriced,
        "next_model_next_windows": retrained,
        "execution_effect": repriced - same_pick_excess,
        "ranking_effect": retrained - repriced,
        "top_decile_jaccard": float(len(same_picks & next_picks) / len(union)) if union else float("nan"),
        "picks": int(len(same_picks)),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db-path", default="data/ptr.db")
    parser.add_argument("--historical-table-same", default="ml_baseline_events_spycandidate")
    parser.add_argument("--live-table-same", default="ml_live_events_spyclean")
    parser.add_argument("--historical-table-next", default="ml_baseline_events_spycandidate_nextclose")
    parser.add_argument("--live-table-next", default="ml_live_events_spyclean_nextclose")
    parser.add_argument("--start-test-year", type=int, default=2020)
    parser.add_argument("--end-test-year", type=int, default=2025)
    parser.add_argument("--top-tickers", type=int, default=100)
    parser.add_argument("--top-names", type=int, default=50)
    parser.add_argument("--max-invariant-violations", type=int, default=0)
    parser.add_argument(
        "--min-matched-share", type=float, default=0.90,
        help="Abort if the matched share of labeled same-close rows in any "
        "row_source falls below this (catches missing-chamber rebuilds)",
    )
    parser.add_argument(
        "--output-dir", default="generated_results/entry_timing_matched"
    )
    args = parser.parse_args(argv)

    out = Path(args.output_dir)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"refusing to overwrite non-empty result directory: {out}")
    out.mkdir(parents=True, exist_ok=True)

    same = load_combined_events(SimpleNamespace(
        db_path=args.db_path, historical_table=args.historical_table_same,
        live_table=args.live_table_same))
    nxt = load_combined_events(SimpleNamespace(
        db_path=args.db_path, historical_table=args.historical_table_next,
        live_table=args.live_table_next))

    matched = matched_intersection(same, nxt)
    coverage = check_matched_coverage(same, matched, min_share=args.min_matched_share)
    print(coverage.to_string(index=False))
    check_shift_invariant(matched, max_violations=args.max_invariant_violations)
    matched_keys = set(matched[KEYS].apply(tuple, axis=1))
    same_m = same[same[KEYS].apply(tuple, axis=1).isin(matched_keys)].copy()
    next_m = nxt[nxt[KEYS].apply(tuple, axis=1).isin(matched_keys)].copy()

    yearly_rows, decomp_rows = [], []
    for year in range(args.start_test_year, args.end_test_year + 1):
        split_same = split_year_with_buckets(
            same_m, year, top_tickers=args.top_tickers, top_names=args.top_names)
        split_next = split_year_with_buckets(
            next_m, year, top_tickers=args.top_tickers, top_names=args.top_names)
        if split_same is None or split_next is None:
            continue
        train_s, _val_s, test_s = split_same
        train_n, _val_n, test_n = split_next
        if len(test_s) != len(test_n):
            raise SystemExit(
                f"{year}: matched arms disagree on test rows "
                f"({len(test_s)} vs {len(test_n)}) - intersection broken")
        for variant in ("baseline", "log1p"):
            s_scores = _fit_scores(train_s, test_s, variant)
            n_scores = _fit_scores(train_n, test_n, variant)
            s_m = evaluate(test_s, s_scores, target_col=TARGET_COL, return_col=RETURN_COL)
            n_m = evaluate(test_n, n_scores, target_col=TARGET_COL, return_col=RETURN_COL)
            yearly_rows.append({
                "test_year": year, "variant": variant, "full_year": year in FULL_YEARS,
                "test_rows": int(len(test_s)),
                "same_auc": s_m["auc"], "next_auc": n_m["auc"],
                "same_top_decile_excess": s_m["mean_return_top_decile"],
                "next_top_decile_excess": n_m["mean_return_top_decile"],
                "signed_change": n_m["mean_return_top_decile"] - s_m["mean_return_top_decile"],
            })
            if variant == "log1p":
                decomp_rows.append({
                    "test_year": year, "full_year": year in FULL_YEARS,
                    **decompose_year(test_s.reset_index(drop=True),
                                     test_n.reset_index(drop=True),
                                     s_scores, n_scores),
                })

    yearly = pd.DataFrame(yearly_rows)
    decomp = pd.DataFrame(decomp_rows)

    def _summary(frame: pd.DataFrame, mask) -> pd.DataFrame:
        sub = frame[mask]
        return (sub.groupby("variant", as_index=False)
                .agg(mean_same_excess=("same_top_decile_excess", "mean"),
                     mean_next_excess=("next_top_decile_excess", "mean"),
                     mean_signed_change=("signed_change", "mean"),
                     mean_abs_change=("signed_change", lambda s: s.abs().mean()),
                     years=("test_year", "size")))

    summary_full = _summary(yearly, yearly["full_year"])
    summary_partial = _summary(yearly, ~yearly["full_year"])

    yearly.to_csv(out / "matched_yearly.csv", index=False)
    decomp.to_csv(out / "matched_decomposition.csv", index=False)
    summary_full.to_csv(out / "matched_summary_full_years.csv", index=False)
    summary_partial.to_csv(out / "matched_summary_partial_years.csv", index=False)
    (out / "run_config.json").write_text(json.dumps(vars(args), indent=2))

    html = f"""<html><head><title>Entry timing, matched intersection</title></head><body>
<h1>Entry-timing comparison on the matched intersection (corrected)</h1>
<p><b>Setup:</b> both arms read from the same frozen canonical snapshot; hard shift
invariant enforced; identical matched rows in training and test; fixed yearly
walk-forward; baseline + log1p GNB. Retrospective development data.
The excluded exploratory sensitivity used stale inputs and is not evidence.</p>
<h2>Complete requested years through 2025</h2>{summary_full.to_html(index=False)}
<h2>Requested years after 2025 (partial; lower evidential weight)</h2>{summary_partial.to_html(index=False)}
<h2>Decomposition (log1p): execution vs ranking</h2>{decomp.to_html(index=False)}
<p>Reading: <code>execution_effect</code> = same picks repriced on next-close
windows minus their same-close value (the cost of waiting one close with an
unchanged ranking). <code>ranking_effect</code> = retrained next-close model
minus repriced same picks (information/pick-composition effect).
<code>top_decile_jaccard</code> = overlap of the two arms' picks.</p>
<h2>Per-year detail</h2>{yearly.to_html(index=False)}
</body></html>"""
    (out / "entry_timing_matched.html").write_text(html, encoding="utf-8")

    print(summary_full.to_string(index=False))
    print(summary_partial.to_string(index=False))
    print(decomp.to_string(index=False))
    print(f"wrote {out}/")


if __name__ == "__main__":
    main()
