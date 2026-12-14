"""Model false negatives: winning trades the log1p GNB does NOT rank highly.

For each test year (walk-forward: train <= Y-2, q90 threshold from Y-1
validation — the exact selection protocol) every test trade gets a score and a
within-year score percentile. A WINNER is a trade with positive 20d SPY-excess;
a winner is MISSED if its score is below the q90 selection threshold.

Because the strategy takes only the top ~10% by design, it mechanically misses
~90% of all winners — that is not a defect. The informative questions are:

1. CAPTURE BY MAGNITUDE: does the model catch the BIG winners at better than
   the ~10% base rate, or is it blind to magnitude?
2. WHAT DO MISSED WINNERS LOOK LIKE: feature comparison of missed vs captured
   winners (Mann-Whitney AUC + Holm across the family) — i.e., which feature
   values push a future winner's score down.
3. THE ROSTER: the biggest missed winners with their full data and features.

Retrospective diagnostic over the requested test years; descriptive; any idea derived from it
(new feature, threshold change) is a modeling decision requiring
validation-only evaluation.
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from compare_gnb_feature_variants import _fit_three_way
from ml_core.datasets import load_combined_events, split_year_with_buckets
from ml_core.feature_config import (
    BASE_NUMERIC_COLS,
    DEFAULT_CATEGORICAL_COLS,
    MOMENTUM_SEPARATE_COLS,
)
from traded_feature_tells import compare_categorical, compare_numeric, holm_adjust

WINNER_COL = "excess_return_20d"
MAGNITUDE_BUCKETS = ((0.0, 0.02), (0.02, 0.05), (0.05, 0.10), (0.10, 0.20), (0.20, np.inf))
TABLE_FEATURES = [
    "committee_sector_match_count",
    "has_committee_sector_match",
    "disclosure_delay_days",
    "trade_size_mid_usd",
    "politician_skill_score_disclosure",
    "ticker_prior_trades_1y",
    "excess_mom_20d",
    "vix_trade_level",
]


def score_all_test_years(
    events: pd.DataFrame,
    *,
    start_test_year: int,
    end_test_year: int,
    top_tickers: int,
    top_names: int,
    variant: str = "baseline",
) -> pd.DataFrame:
    """Score every test row with the walk-forward protocol; flag selection."""
    frames = []
    for year in range(start_test_year, end_test_year + 1):
        split = split_year_with_buckets(events, year, top_tickers=top_tickers, top_names=top_names)
        if split is None:
            continue
        train, validation, test = split
        val_scores, test_scores, _vm, _tm, _fc = _fit_three_way(variant, train, validation, test)
        q90 = float(pd.Series(val_scores).quantile(0.90))
        out = test.copy()
        out["score"] = np.asarray(test_scores)
        out["score_percentile"] = out["score"].rank(pct=True)
        out["selected"] = out["score"] >= q90
        out["test_year"] = int(year)
        frames.append(out)
    if not frames:
        raise SystemExit("no test years scored")
    scored = pd.concat(frames, ignore_index=True)
    ex = pd.to_numeric(scored[WINNER_COL], errors="coerce")
    scored = scored[ex.notna()].copy()
    scored["excess"] = pd.to_numeric(scored[WINNER_COL], errors="coerce")
    scored["winner"] = scored["excess"] > 0
    return scored


def capture_by_magnitude(scored: pd.DataFrame) -> pd.DataFrame:
    """Selection (capture) rate of winners, bucketed by excess size."""
    winners = scored[scored["winner"]]
    rows = []
    for lo, hi in MAGNITUDE_BUCKETS:
        m = winners[(winners["excess"] >= lo) & (winners["excess"] < hi)]
        if m.empty:
            continue
        rows.append(
            {
                "excess_bucket": f"{lo*100:.0f}-{'inf' if np.isinf(hi) else f'{hi*100:.0f}'}%",
                "n_winners": int(len(m)),
                "n_captured": int(m["selected"].sum()),
                "capture_rate": float(m["selected"].mean()),
                "mean_score_percentile": float(m["score_percentile"].mean()),
            }
        )
    base = scored["selected"].mean()
    for r in rows:
        r["base_selection_rate"] = float(base)
    return pd.DataFrame(rows)


def yearly_recall(scored: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for year, g in scored.groupby("test_year"):
        w = g[g["winner"]]
        big = w[w["excess"] >= 0.10]
        rows.append(
            {
                "test_year": int(year),
                "test_rows": int(len(g)),
                "winners": int(len(w)),
                "winners_captured": int(w["selected"].sum()),
                "winner_recall": float(w["selected"].mean()) if len(w) else float("nan"),
                "big_winners_10pct_plus": int(len(big)),
                "big_captured": int(big["selected"].sum()),
                "big_capture_rate": float(big["selected"].mean()) if len(big) else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def build_html(
    yearly: pd.DataFrame,
    magnitude: pd.DataFrame,
    num_tells: pd.DataFrame,
    cat_levels: pd.DataFrame,
    top_missed: pd.DataFrame,
    *,
    n_test: int,
    n_winners: int,
    n_missed: int,
    family_size: int,
    n_sig: int,
    top100_captured: int,
) -> str:
    def pct(v, d=0):
        return "" if pd.isna(v) else f"{v*100:.{d}f}%"

    yr = "".join(
        f"<tr><td>{r.test_year}</td><td class='num'>{r.test_rows}</td><td class='num'>{r.winners}</td>"
        f"<td class='num'>{r.winners_captured}</td><td class='num'>{pct(r.winner_recall)}</td>"
        f"<td class='num'>{r.big_winners_10pct_plus}</td><td class='num'>{pct(r.big_capture_rate)}</td></tr>"
        for r in yearly.itertuples(index=False)
    )
    mag = "".join(
        f"<tr><td>{r.excess_bucket}</td><td class='num'>{r.n_winners}</td><td class='num'>{r.n_captured}</td>"
        f"<td class='num'><b>{pct(r.capture_rate)}</b></td><td class='num'>{pct(r.base_selection_rate)}</td>"
        f"<td class='num'>{pct(r.mean_score_percentile)}</td></tr>"
        for r in magnitude.itertuples(index=False)
    )
    tells = "".join(
        f"<tr><td><code>{r.feature}</code></td><td class='num'>{r.auc_winner_higher:.3f}</td>"
        f"<td class='num'>{r.winner_mean:.4f}</td><td class='num'>{r.loser_mean:.4f}</td>"
        f"<td class='num'>{r.p_unadjusted:.4f}</td><td class='num'>{r.p_holm:.4f}</td>"
        f"<td class='num'>{'<b>yes</b>' if r.p_holm < 0.05 else 'no'}</td></tr>"
        for r in num_tells.head(12).itertuples(index=False)
    )
    lvl = "".join(
        f"<tr><td><code>{r.feature}</code></td><td>{r.level}</td><td class='num'>{r.n}</td>"
        f"<td class='num'>{pct(r.win_rate)}</td><td class='num'>{r.win_rate_minus_base*100:+.0f}pp</td></tr>"
        for r in cat_levels.head(8).itertuples(index=False)
    )

    def feat_cells(r):
        return "".join(f"<td class='num'>{getattr(r, c):.3g}</td>" for c in TABLE_FEATURES)

    missed_rows = "".join(
        f"<tr><td>{r.test_year}</td><td>{r.ticker_normalized}</td><td>{str(r.name_)[:24]}</td>"
        f"<td class='num'>{r.excess*100:+.1f}%</td><td class='num'>{pct(r.score_percentile)}</td>"
        + feat_cells(r) + "</tr>"
        for r in top_missed.itertuples(index=False)
    )
    feat_heads = "".join(f"<th class='num'>{c.replace('_', ' ')}</th>" for c in TABLE_FEATURES)
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Winners the model misses (false negatives)</title>
<style>
:root{{--bg:#f4f6f9;--paper:#fff;--ink:#16212b;--muted:#5b6b7b;--line:#dce3ec;--head:#eef2f7;--warnbg:#fdf3df;--warnln:#caa53d;--warnink:#5c4a18}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--ink);font-family:"Segoe UI",Roboto,Arial,sans-serif;line-height:1.5}}
main{{max-width:1160px;margin:0 auto;padding:34px 22px 64px}}h1{{font-size:24px;margin:0 0 4px}}.sub{{color:var(--muted);margin:0 0 16px}}
h2{{font-size:18px;margin:26px 0 6px;padding-bottom:5px;border-bottom:2px solid var(--line)}}p{{color:#33414f;max-width:960px}}
table{{width:100%;border-collapse:collapse;background:var(--paper);border:1px solid var(--line);border-radius:8px;overflow:hidden;font-size:12.5px;margin:12px 0}}
th,td{{padding:6px 8px;border-bottom:1px solid var(--line);text-align:left;white-space:nowrap}}th{{background:var(--head);font-weight:700;font-size:11.5px}}
td.num,th.num{{text-align:right;font-variant-numeric:tabular-nums}}
.warn{{background:var(--warnbg);border:1px solid var(--warnln);border-left:5px solid var(--warnln);border-radius:8px;padding:12px 16px;margin:16px 0;color:var(--warnink)}}
code{{background:#eef2f7;border:1px solid var(--line);border-radius:5px;padding:1px 5px;font-size:11.5px}}
</style></head><body><main>
<h1>Winners the model misses — false negatives of the log1p GNB</h1>
<p class="sub">Walk-forward scores over every test row 2022&ndash;2026 ({n_test} trades; {n_winners} winners; {n_missed} winners scored below the q90 selection threshold) &middot; leakage-safe protocol</p>
<h2>1 &middot; Recall per year</h2>
<p>The strategy takes only ~10% of trades by design, so missing ~90% of winners is mechanical, not a defect. The question is whether the top decile catches winners — especially BIG ones — at better than the ~10-13% base selection rate.</p>
<table><thead><tr><th>Year</th><th class="num">Test rows</th><th class="num">Winners</th><th class="num">Captured</th><th class="num">Recall</th>
<th class="num">Big winners (&ge;10% excess)</th><th class="num">Big capture rate</th></tr></thead><tbody>{yr}</tbody></table>
<h2>2 &middot; Does the model catch the big ones? Capture rate by winner size</h2>
<p>Of the 100 largest winners pooled across years, the model selected <b>{top100_captured}</b>. Capture above the base selection rate means the model preferentially finds that bucket.</p>
<table><thead><tr><th>Winner size (20d excess)</th><th class="num">Winners</th><th class="num">Captured</th><th class="num">Capture rate</th>
<th class="num">Base selection rate</th><th class="num">Mean score percentile</th></tr></thead><tbody>{mag}</tbody></table>
<h2>3 &middot; What do missed winners look like? (missed vs captured winners)</h2>
<p>AUC &gt; 0.5 = missed winners have HIGHER values of the feature than captured winners; &lt; 0.5 = lower. This largely recovers what the model keys on — it shows the feature profile that makes a future winner invisible to it. {n_sig} of {family_size} features survive Holm.</p>
<table><thead><tr><th>Feature</th><th class="num">AUC (missed higher)</th><th class="num">Missed mean</th><th class="num">Captured mean</th>
<th class="num">p unadj.</th><th class="num">p Holm</th><th class="num">Significant?</th></tr></thead><tbody>{tells}</tbody></table>
<table><thead><tr><th>Categorical</th><th>Level</th><th class="num">n (winners)</th><th class="num">% missed</th><th class="num">vs base</th></tr></thead><tbody>{lvl}</tbody></table>
<h2>4 &middot; The 30 biggest missed winners (full data in the CSV)</h2>
<table><thead><tr><th>Year</th><th>Ticker</th><th>Politician</th><th class="num">20d excess</th><th class="num">Score pctile</th>{feat_heads}</tr></thead>
<tbody>{missed_rows}</tbody></table>
<div class="warn"><b>Read with care.</b> Retrospective diagnostic under the leakage-safe walk-forward protocol; a top-decile strategy misses most winners BY DESIGN. Capture rises with winner magnitude in this sample, but spike-driven outcomes (single-day jumps) remain largely invisible to pre-entry features and 2026 is incomplete. Any feature idea taken from section 3 is a NEW modeling decision requiring validation-only evaluation. The "% missed" categorical table conditions on winners only. Full per-trade data incl. every feature: <code>missed_winners_all.csv</code>.</div>
<p class="sub">Source: <code>ml/missed_winners_analysis.py</code>. Data: <code>missed_winners_all.csv</code>, <code>capture_by_magnitude.csv</code>, <code>yearly_recall.csv</code>, <code>missed_vs_captured_tells.csv</code>.</p>
</main></body></html>"""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Winners the model scores below the selection threshold.")
    parser.add_argument("--db-path", default="data/ptr.db")
    parser.add_argument("--historical-table", default="ml_baseline_events_spycandidate")
    parser.add_argument("--live-table", default="ml_live_events_spyclean")
    parser.add_argument("--start-test-year", type=int, default=2020)
    parser.add_argument("--end-test-year", type=int, default=2025)
    parser.add_argument("--top-tickers", type=int, default=100)
    parser.add_argument("--top-names", type=int, default=50)
    parser.add_argument("--variant", default="baseline", choices=("baseline", "log1p"))
    parser.add_argument("--output-dir", default="generated_results/missed_winners")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    events = load_combined_events(
        SimpleNamespace(db_path=args.db_path, historical_table=args.historical_table, live_table=args.live_table)
    )
    scored = score_all_test_years(
        events,
        start_test_year=args.start_test_year,
        end_test_year=args.end_test_year,
        top_tickers=args.top_tickers,
        top_names=args.top_names,
        variant=args.variant,
    )

    yearly = yearly_recall(scored)
    magnitude = capture_by_magnitude(scored)
    winners = scored[scored["winner"]]
    top100_captured = int(winners.nlargest(100, "excess")["selected"].sum())

    # Missed vs captured winners: reuse the tells machinery (group A = missed).
    missed_flag = ~winners["selected"]
    numeric_cols = [*BASE_NUMERIC_COLS, *MOMENTUM_SEPARATE_COLS]
    num = compare_numeric(winners, numeric_cols, missed_flag)
    cat_feat, cat_levels = compare_categorical(winners, list(DEFAULT_CATEGORICAL_COLS), missed_flag)
    family = pd.concat([num[["feature", "p_unadjusted"]], cat_feat[["feature", "p_unadjusted"]]], ignore_index=True)
    family["p_holm"] = holm_adjust(family["p_unadjusted"])
    num = num.merge(family, on=["feature", "p_unadjusted"], how="left")
    n_sig = int((family["p_holm"] < 0.05).sum())

    missed = winners[~winners["selected"]].copy()
    keep_cols = [
        "test_year", "ticker_normalized", "name", "filed_date", "entry_date",
        "score", "score_percentile", "excess", "forward_return_20d",
        *TABLE_FEATURES,
        *[c for c in numeric_cols if c not in TABLE_FEATURES],
        *[c for c in DEFAULT_CATEGORICAL_COLS if c in missed.columns],
    ]
    missed_out = missed[[c for c in keep_cols if c in missed.columns]].sort_values("excess", ascending=False)
    top_missed = missed_out.head(30).rename(columns={"name": "name_"})

    missed_out.to_csv(out / "missed_winners_all.csv", index=False)
    magnitude.to_csv(out / "capture_by_magnitude.csv", index=False)
    yearly.to_csv(out / "yearly_recall.csv", index=False)
    num.to_csv(out / "missed_vs_captured_tells.csv", index=False)
    (out / "missed_winners.html").write_text(
        build_html(
            yearly, magnitude, num, cat_levels, top_missed,
            n_test=int(len(scored)), n_winners=int(len(winners)),
            n_missed=int((~winners["selected"]).sum()),
            family_size=int(len(family)), n_sig=n_sig, top100_captured=top100_captured,
        ),
        encoding="utf-8",
    )

    print(json.dumps({
        "test_rows": int(len(scored)),
        "winners": int(len(winners)),
        "missed_winners": int((~winners["selected"]).sum()),
        "top100_biggest_winners_captured": top100_captured,
        "capture_by_magnitude": magnitude.round(4).to_dict("records"),
        "yearly": yearly.round(4).to_dict("records"),
        "holm_significant_tells": n_sig,
        "top_tells": num.head(6)[["feature", "auc_winner_higher", "p_holm"]].round(4).to_dict("records"),
        "output_dir": str(out),
    }, indent=2))


if __name__ == "__main__":
    main()
