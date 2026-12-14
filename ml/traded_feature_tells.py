"""Feature-level winner-vs-loser comparison on the traded (selected) set.

For every model feature, compare its distribution between winning and losing
selected trades (winner = 20d SPY-excess > 0, the modeled objective) and rank
features by SEPARATION:

- numeric: per-feature AUC = P(random winner's value > random loser's value)
  from the Mann-Whitney U statistic (0.5 = no tell; distance from 0.5 is the
  effect), plus winner/loser means, standardized mean difference, and the
  UNADJUSTED two-sided Mann-Whitney p-value;
- categorical: win rate per level (with counts) and an unadjusted chi-square
  p-value per feature;
- Holm correction across the whole family of tested features, so a "tell"
  must survive multiple testing before it is called significant.

With ~900 trades and ~30 features, 1-2 features will look "significant" at
p<0.05 by chance alone — that is exactly what Holm guards against. Any tell
found here is RETROSPECTIVE and within the already-selected top band; using it
to filter trades would be a new modeling decision requiring validation-only
evaluation; it is not evidence for an additional trading rule.
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy import stats

from ml_core.datasets import load_combined_events
from ml_core.feature_config import (
    BASE_NUMERIC_COLS,
    DEFAULT_CATEGORICAL_COLS,
    MOMENTUM_SEPARATE_COLS,
)
from traded_score_spike_analysis import select_traded

WINNER_COL = "excess_return_20d"
MIN_GROUP_N = 20      # per-group minimum for a numeric test
MIN_LEVEL_N = 15      # minimum rows for a categorical level row


def compare_numeric(sel: pd.DataFrame, cols: list[str], winner: pd.Series) -> pd.DataFrame:
    rows = []
    for col in cols:
        if col not in sel.columns:
            continue
        x = pd.to_numeric(sel[col], errors="coerce")
        w = x[winner].dropna()
        l = x[~winner].dropna()
        if len(w) < MIN_GROUP_N or len(l) < MIN_GROUP_N:
            continue
        if w.nunique() <= 1 and l.nunique() <= 1 and w.iloc[0] == l.iloc[0]:
            continue  # constant feature, no information
        u, p = stats.mannwhitneyu(w, l, alternative="two-sided")
        auc = float(u / (len(w) * len(l)))
        pooled = np.sqrt((w.var(ddof=1) + l.var(ddof=1)) / 2.0)
        d = float((w.mean() - l.mean()) / pooled) if pooled > 0 else float("nan")
        rows.append(
            {
                "feature": col,
                "n_winners": int(len(w)),
                "n_losers": int(len(l)),
                "winner_mean": float(w.mean()),
                "loser_mean": float(l.mean()),
                "winner_median": float(w.median()),
                "loser_median": float(l.median()),
                "auc_winner_higher": auc,
                "separation": abs(auc - 0.5),
                "cohens_d": d,
                "p_unadjusted": float(p),
            }
        )
    return pd.DataFrame(rows).sort_values("separation", ascending=False).reset_index(drop=True)


def compare_categorical(sel: pd.DataFrame, cols: list[str], winner: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-feature chi-square + per-level win rates."""
    feat_rows, level_rows = [], []
    base_rate = float(winner.mean())
    for col in cols:
        if col not in sel.columns:
            continue
        vals = sel[col].astype(str).fillna("missing")
        counts = vals.value_counts()
        keep_levels = counts[counts >= MIN_LEVEL_N].index
        mask = vals.isin(keep_levels)
        if mask.sum() < 2 * MIN_GROUP_N or len(keep_levels) < 2:
            continue
        table = pd.crosstab(vals[mask], winner[mask])
        if table.shape[1] < 2:
            continue
        chi2, p, dof, _ = stats.chi2_contingency(table)
        feat_rows.append(
            {
                "feature": col,
                "n_levels_tested": int(len(keep_levels)),
                "n_rows": int(mask.sum()),
                "chi2": float(chi2),
                "p_unadjusted": float(p),
            }
        )
        for level in keep_levels:
            lm = vals == level
            level_rows.append(
                {
                    "feature": col,
                    "level": level,
                    "n": int(lm.sum()),
                    "win_rate": float(winner[lm].mean()),
                    "win_rate_minus_base": float(winner[lm].mean() - base_rate),
                }
            )
    feat_df = pd.DataFrame(feat_rows)
    level_df = pd.DataFrame(level_rows)
    if not level_df.empty:
        level_df = level_df.sort_values("win_rate_minus_base", ascending=False).reset_index(drop=True)
    return feat_df, level_df


def holm_adjust(p_values: pd.Series) -> pd.Series:
    """Holm step-down adjusted p-values (family = every tested feature)."""
    p = p_values.to_numpy(dtype=float)
    order = np.argsort(p)
    m = p.size
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return pd.Series(adj, index=p_values.index)


def build_html(num: pd.DataFrame, cat_feat: pd.DataFrame, cat_levels: pd.DataFrame, *, n_trades: int, n_winners: int, family_size: int, n_holm_significant: int) -> str:
    def f4(v):
        return "" if pd.isna(v) else f"{v:.4f}"

    def f3(v):
        return "" if pd.isna(v) else f"{v:.3f}"

    def sig_mark(adj_p):
        return "<b>yes</b>" if adj_p < 0.05 else "no"

    num_rows = "".join(
        f"<tr><td><code>{r.feature}</code></td><td class='num'>{f3(r.auc_winner_higher)}</td>"
        f"<td class='num'>{f3(r.cohens_d)}</td>"
        f"<td class='num'>{f4(r.winner_mean)}</td><td class='num'>{f4(r.loser_mean)}</td>"
        f"<td class='num'>{f4(r.winner_median)}</td><td class='num'>{f4(r.loser_median)}</td>"
        f"<td class='num'>{f4(r.p_unadjusted)}</td><td class='num'>{f4(r.p_holm)}</td>"
        f"<td class='num'>{sig_mark(r.p_holm)}</td></tr>"
        for r in num.itertuples(index=False)
    )
    cat_rows = "".join(
        f"<tr><td><code>{r.feature}</code></td><td class='num'>{r.n_levels_tested}</td><td class='num'>{r.n_rows}</td>"
        f"<td class='num'>{f3(r.chi2)}</td><td class='num'>{f4(r.p_unadjusted)}</td><td class='num'>{f4(r.p_holm)}</td>"
        f"<td class='num'>{sig_mark(r.p_holm)}</td></tr>"
        for r in cat_feat.itertuples(index=False)
    ) if not cat_feat.empty else ""
    level_rows = "".join(
        f"<tr><td><code>{r.feature}</code></td><td>{r.level}</td><td class='num'>{r.n}</td>"
        f"<td class='num'>{r.win_rate*100:.0f}%</td><td class='num'>{r.win_rate_minus_base*100:+.0f}pp</td></tr>"
        for r in cat_levels.itertuples(index=False)
    ) if not cat_levels.empty else ""
    base = n_winners / n_trades
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Winner-vs-loser feature tells (traded set)</title>
<style>
:root{{--bg:#f4f6f9;--paper:#fff;--ink:#16212b;--muted:#5b6b7b;--line:#dce3ec;--head:#eef2f7;--warnbg:#fdf3df;--warnln:#caa53d;--warnink:#5c4a18}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--ink);font-family:"Segoe UI",Roboto,Arial,sans-serif;line-height:1.5}}
main{{max-width:1080px;margin:0 auto;padding:34px 22px 64px}}h1{{font-size:24px;margin:0 0 4px}}.sub{{color:var(--muted);margin:0 0 16px}}
h2{{font-size:18px;margin:26px 0 6px;padding-bottom:5px;border-bottom:2px solid var(--line)}}p{{color:#33414f;max-width:940px}}
table{{width:100%;border-collapse:collapse;background:var(--paper);border:1px solid var(--line);border-radius:8px;overflow:hidden;font-size:13px;margin:12px 0}}
th,td{{padding:7px 9px;border-bottom:1px solid var(--line);text-align:left;white-space:nowrap}}th{{background:var(--head);font-weight:700;font-size:12px}}
td.num,th.num{{text-align:right;font-variant-numeric:tabular-nums}}
.warn{{background:var(--warnbg);border:1px solid var(--warnln);border-left:5px solid var(--warnln);border-radius:8px;padding:12px 16px;margin:16px 0;color:var(--warnink)}}
code{{background:#eef2f7;border:1px solid var(--line);border-radius:5px;padding:1px 5px;font-size:12px}}
</style></head><body><main>
<h1>Winner-vs-loser feature comparison on the traded set</h1>
<p class="sub">Selected trades under the requested GNB variant and test years ({n_trades} trades; {n_winners} winners = {base*100:.0f}% by 20d SPY-excess &gt; 0) &middot; features sorted by separation</p>
<h2>How to read</h2>
<p><b>AUC</b> = probability that a randomly drawn winner has a higher value of the feature than a randomly drawn loser: 0.5 = no tell, distance from 0.5 is the effect size (0.55 is already a weak tell). <b>p (unadjusted)</b> is the raw Mann-Whitney / chi-square p-value; with {family_size} features tested, expect ~{max(1, round(family_size*0.05))} below 0.05 by pure chance, so only the <b>Holm-adjusted</b> column decides significance. Any surviving tell is retrospective and would need validation-only evaluation before use.</p>
<h2>Numeric features (sorted by separation)</h2>
<table><thead><tr><th>Feature</th><th class="num">AUC (winner higher)</th><th class="num">Cohen's d</th>
<th class="num">Winner mean</th><th class="num">Loser mean</th><th class="num">Winner median</th><th class="num">Loser median</th>
<th class="num">p unadj.</th><th class="num">p Holm</th><th class="num">Significant?</th></tr></thead><tbody>{num_rows}</tbody></table>
<h2>Categorical features</h2>
<table><thead><tr><th>Feature</th><th class="num">Levels</th><th class="num">Rows</th><th class="num">Chi-square</th><th class="num">p unadj.</th><th class="num">p Holm</th><th class="num">Significant?</th></tr></thead><tbody>{cat_rows}</tbody></table>
<h2>Win rate by category level (base rate {base*100:.0f}%)</h2>
<table><thead><tr><th>Feature</th><th>Level</th><th class="num">n</th><th class="num">Win rate</th><th class="num">vs base</th></tr></thead><tbody>{level_rows}</tbody></table>
<div class="warn"><b>Read with care.</b> {n_holm_significant} of {family_size} tested features survive Holm at 0.05. Winner = 20d SPY-excess &gt; 0 among ALREADY-SELECTED trades (top score band), so range restriction mutes features the model already uses. Level-vs-base gaps on small n are noise; holding windows overlap; the requested test years are retrospective development data. A surviving tell is a candidate for a validation-only follow-up, not a tradable rule.</div>
<p class="sub">Source: <code>ml/traded_feature_tells.py</code>. Data: <code>numeric_tells.csv</code>, <code>categorical_tells.csv</code>, <code>categorical_level_win_rates.csv</code>.</p>
</main></body></html>"""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Winner-vs-loser feature tells on the traded set.")
    parser.add_argument("--db-path", default="data/ptr.db")
    parser.add_argument("--historical-table", default="ml_baseline_events_spycandidate")
    parser.add_argument("--live-table", default="ml_live_events_spyclean")
    parser.add_argument("--start-test-year", type=int, default=2020)
    parser.add_argument("--end-test-year", type=int, default=2025)
    parser.add_argument("--top-tickers", type=int, default=100)
    parser.add_argument("--top-names", type=int, default=50)
    parser.add_argument("--variant", default="baseline", choices=("baseline", "log1p"))
    parser.add_argument("--output-dir", default="generated_results/traded_feature_tells")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    events = load_combined_events(
        SimpleNamespace(db_path=args.db_path, historical_table=args.historical_table, live_table=args.live_table)
    )
    events = events[events["entry_date"].notna()].copy()
    events["entry_date"] = pd.to_datetime(events["entry_date"])

    sel = select_traded(
        events,
        start_test_year=args.start_test_year,
        end_test_year=args.end_test_year,
        top_tickers=args.top_tickers,
        top_names=args.top_names,
        variant=args.variant,
    )
    ex = pd.to_numeric(sel[WINNER_COL], errors="coerce")
    sel = sel[ex.notna()].copy()
    winner = pd.to_numeric(sel[WINNER_COL], errors="coerce") > 0

    numeric_cols = [*BASE_NUMERIC_COLS, *MOMENTUM_SEPARATE_COLS, "score"]
    categorical_cols = list(DEFAULT_CATEGORICAL_COLS) + ["band"]

    num = compare_numeric(sel, numeric_cols, winner)
    cat_feat, cat_levels = compare_categorical(sel, categorical_cols, winner)

    family = pd.concat(
        [num[["feature", "p_unadjusted"]], cat_feat[["feature", "p_unadjusted"]]],
        ignore_index=True,
    )
    family["p_holm"] = holm_adjust(family["p_unadjusted"])
    num = num.merge(family, on=["feature", "p_unadjusted"], how="left")
    if not cat_feat.empty:
        cat_feat = cat_feat.merge(family, on=["feature", "p_unadjusted"], how="left")
    n_sig = int((family["p_holm"] < 0.05).sum())

    num.to_csv(out / "numeric_tells.csv", index=False)
    cat_feat.to_csv(out / "categorical_tells.csv", index=False)
    cat_levels.to_csv(out / "categorical_level_win_rates.csv", index=False)
    (out / "traded_feature_tells.html").write_text(
        build_html(
            num, cat_feat, cat_levels,
            n_trades=int(len(sel)), n_winners=int(winner.sum()),
            family_size=int(len(family)), n_holm_significant=n_sig,
        ),
        encoding="utf-8",
    )

    print(json.dumps({
        "trades": int(len(sel)),
        "winners": int(winner.sum()),
        "family_size": int(len(family)),
        "holm_significant": n_sig,
        "top_numeric": num.head(8)[["feature", "auc_winner_higher", "p_unadjusted", "p_holm"]].round(4).to_dict("records"),
        "categorical": cat_feat.round(4).to_dict("records") if not cat_feat.empty else [],
        "top_levels": cat_levels.head(6).round(3).to_dict("records") if not cat_levels.empty else [],
        "bottom_levels": cat_levels.tail(6).round(3).to_dict("records") if not cat_levels.empty else [],
        "output_dir": str(out),
    }, indent=2))


if __name__ == "__main__":
    main()
