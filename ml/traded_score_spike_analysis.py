"""Score ranking and win/loss dynamics of the trades the portfolio selects.

Reproduces the requested portfolio selection (chosen GNB variant, train <= Y-2,
q90/q95 thresholds from the Y-1 validation scores, test rows with
score >= q90 are "traded"; score >= q95 gets the larger notional) and answers:

1. RANKINGS: how many selected trades sit in the top band (>= validation q95)?
   What are their score values? How saturated are GNB probabilities — how many
   "100%" scores (a known GaussianNB overconfidence artifact: correlated
   evidence multiplies, pushing probabilities to ~1.0)?
2. DIFFERENTIATION: within the selected set, does a higher score mean a higher
   win rate or excess (band win rates, score-vs-outcome Spearman)?
3. DYNAMICS: do winners win gradually or in spikes; do losers lose gradually or
   spike up first? From daily closes over the 20-session hold: the best/worst
   single day's share of the net move (uniform benchmark: 1/20 = 5%), share of
   up days, and whether losers peaked >= +2% before ending down.

Selected signals (score >= q90) are analyzed; actual fills are the subset that
passes the cash constraint. Winner/loser is the trade's own 20-session RAW
return (account view); the SPY-excess label is reported beside it. Descriptive,
retrospective over the requested test years.
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from compare_gnb_feature_variants import _fit_three_way
from ml_core.datasets import load_combined_events, split_year_with_buckets
from ml_core.portfolio import build_price_lookup, load_prices, price_key

HOLD = 20
SPIKE_PEAK = 0.02  # a loser "had a winning spike" if its running peak reached +2%


def select_traded(
    events: pd.DataFrame,
    *,
    start_test_year: int,
    end_test_year: int,
    top_tickers: int,
    top_names: int,
    variant: str = "baseline",
) -> pd.DataFrame:
    """Per-year portfolio selection with scores and bands, pooled."""
    frames = []
    for year in range(start_test_year, end_test_year + 1):
        split = split_year_with_buckets(events, year, top_tickers=top_tickers, top_names=top_names)
        if split is None:
            continue
        train, validation, test = split
        val_scores, test_scores, _vm, _tm, _fc = _fit_three_way(variant, train, validation, test)
        q90 = float(pd.Series(val_scores).quantile(0.90))
        q95 = float(pd.Series(val_scores).quantile(0.95))
        keep = test_scores >= q90
        sel = test[keep].copy()
        sel["score"] = np.asarray(test_scores)[keep]
        sel["band"] = np.where(sel["score"] >= q95, "q95_plus", "q90_95")
        sel["test_year"] = int(year)
        sel["val_q90"] = q90
        sel["val_q95"] = q95
        frames.append(sel)
    if not frames:
        raise SystemExit("no selected trades produced")
    return pd.concat(frames, ignore_index=True)


def score_summary(sel: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Band counts/score stats per year + pooled saturation shares."""
    rows = []
    for (year, band), g in sel.groupby(["test_year", "band"]):
        rows.append(
            {
                "test_year": int(year),
                "band": band,
                "n": int(len(g)),
                "score_min": float(g["score"].min()),
                "score_median": float(g["score"].median()),
                "score_max": float(g["score"].max()),
                "val_q90": float(g["val_q90"].iloc[0]),
                "val_q95": float(g["val_q95"].iloc[0]),
            }
        )
    s = sel["score"].to_numpy(dtype=float)
    saturation = {
        "n_selected": int(s.size),
        "share_score_ge_0_99": float((s >= 0.99).mean()),
        "share_score_ge_0_999": float((s >= 0.999).mean()),
        "share_score_ge_1_minus_1e_12": float((s >= 1.0 - 1e-12).mean()),
        "n_exactly_1": int((s == 1.0).sum()),
        "share_q95_plus": float((sel["band"] == "q95_plus").mean()),
    }
    return pd.DataFrame(rows), saturation


def band_outcomes(sel: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Win rates / mean excess by band + score-vs-outcome rank correlation."""
    rows = []
    for band, g in sel.groupby("band"):
        ex = pd.to_numeric(g["excess_return_20d"], errors="coerce")
        raw = pd.to_numeric(g["forward_return_20d"], errors="coerce")
        rows.append(
            {
                "band": band,
                "n": int(len(g)),
                "win_rate_excess": float((ex > 0).mean()),
                "mean_excess_20d": float(ex.mean()),
                "win_rate_raw": float((raw > 0).mean()),
                "mean_raw_20d": float(raw.mean()),
            }
        )
    ex_all = pd.to_numeric(sel["excess_return_20d"], errors="coerce")
    ok = ex_all.notna()
    corr = {
        "spearman_score_vs_excess": float(sel.loc[ok, "score"].rank().corr(ex_all[ok].rank())),
        "n": int(ok.sum()),
    }
    return pd.DataFrame(rows), corr


def spike_metrics(prices: np.ndarray) -> dict | None:
    """Per-trade dynamics over the 20-session hold from closes p0..p20."""
    if prices.size < HOLD + 1 or np.any(prices <= 0):
        return None
    logret = np.diff(np.log(prices[: HOLD + 1]))
    total = float(logret.sum())
    cum = np.cumsum(logret)
    out = {
        "raw_20d": float(np.expm1(total)),
        "total_logret": total,
        "best_day": float(logret.max()),
        "worst_day": float(logret.min()),
        "pos_day_share": float((logret > 0).mean()),
        "peak_cum": float(np.expm1(cum.max())),
        "peak_session": int(cum.argmax()) + 1,
        "trough_cum": float(np.expm1(cum.min())),
    }
    out["winner"] = out["raw_20d"] > 0
    if total > 0:
        out["spike_share"] = float(logret.max() / total)
    elif total < 0:
        out["spike_share"] = float(logret.min() / total)  # worst day's share of the loss
    else:
        out["spike_share"] = float("nan")
    return out


def summarize_spikes(paths: pd.DataFrame) -> pd.DataFrame:
    """Winner/loser dynamics aggregates. spike_share = the single most helpful
    (winners) / most harmful (losers) day's share of the net log move; a
    uniform 20-day move gives 0.05, one-day moves give ~1."""
    rows = []
    for name, g in (("winners", paths[paths["winner"]]), ("losers", paths[~paths["winner"]])):
        if g.empty:
            continue
        rows.append(
            {
                "group": name,
                "n": int(len(g)),
                "median_spike_share": float(g["spike_share"].median()),
                "pct_spike_share_ge_50pct": float((g["spike_share"] >= 0.5).mean()),
                "pct_spike_share_ge_100pct": float((g["spike_share"] >= 1.0).mean()),
                "median_pos_day_share": float(g["pos_day_share"].median()),
                "median_raw_20d": float(g["raw_20d"].median()),
                "pct_peak_ge_2pct": float((g["peak_cum"] >= SPIKE_PEAK).mean()),
                "median_peak_session": float(g["peak_session"].median()),
                "pct_trough_le_minus2pct": float((g["trough_cum"] <= -SPIKE_PEAK).mean()),
            }
        )
    return pd.DataFrame(rows)


def build_paths(sel: pd.DataFrame, price_lookup: dict) -> pd.DataFrame:
    rows = []
    for _, r in sel.iterrows():
        series = price_lookup.get(price_key(r))
        if series is None:
            continue
        future = series[series.index > pd.Timestamp(r["entry_date"])]
        m = spike_metrics(future.to_numpy(dtype=float))
        if m is None:
            continue
        rows.append({"test_year": r["test_year"], "band": r["band"], "score": r["score"], **m})
    return pd.DataFrame(rows)


def build_html(by_year: pd.DataFrame, sat: dict, bands: pd.DataFrame, corr: dict, spikes: pd.DataFrame, *, n_paths: int) -> str:
    def pct(v, d=0):
        return "" if pd.isna(v) else f"{v*100:.{d}f}%"

    yr_rows = "".join(
        f"<tr><td>{r.test_year}</td><td>{r.band}</td><td class='num'>{r.n}</td>"
        f"<td class='num'>{r.val_q90:.4f}</td><td class='num'>{r.val_q95:.4f}</td>"
        f"<td class='num'>{r.score_min:.4f}</td><td class='num'>{r.score_median:.4f}</td><td class='num'>{r.score_max:.6f}</td></tr>"
        for r in by_year.itertuples(index=False)
    )
    band_rows = "".join(
        f"<tr><td>{r.band}</td><td class='num'>{r.n}</td><td class='num'>{pct(r.win_rate_excess)}</td>"
        f"<td class='num'>{r.mean_excess_20d*100:+.2f}%</td><td class='num'>{pct(r.win_rate_raw)}</td>"
        f"<td class='num'>{r.mean_raw_20d*100:+.2f}%</td></tr>"
        for r in bands.itertuples(index=False)
    )
    spike_rows = "".join(
        f"<tr><td>{r.group}</td><td class='num'>{r.n}</td><td class='num'>{pct(r.median_spike_share)}</td>"
        f"<td class='num'>{pct(r.pct_spike_share_ge_50pct)}</td><td class='num'>{pct(r.pct_spike_share_ge_100pct)}</td>"
        f"<td class='num'>{pct(r.median_pos_day_share)}</td><td class='num'>{r.median_raw_20d*100:+.2f}%</td>"
        f"<td class='num'>{pct(r.pct_peak_ge_2pct)}</td><td class='num'>{r.median_peak_session:.0f}</td>"
        f"<td class='num'>{pct(r.pct_trough_le_minus2pct)}</td></tr>"
        for r in spikes.itertuples(index=False)
    )
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Traded-score rankings and win/loss dynamics</title>
<style>
:root{{--bg:#f4f6f9;--paper:#fff;--ink:#16212b;--muted:#5b6b7b;--line:#dce3ec;--head:#eef2f7;--warnbg:#fdf3df;--warnln:#caa53d;--warnink:#5c4a18}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--ink);font-family:"Segoe UI",Roboto,Arial,sans-serif;line-height:1.5}}
main{{max-width:1020px;margin:0 auto;padding:34px 22px 64px}}h1{{font-size:24px;margin:0 0 4px}}.sub{{color:var(--muted);margin:0 0 16px}}
h2{{font-size:18px;margin:26px 0 6px;padding-bottom:5px;border-bottom:2px solid var(--line)}}p{{color:#33414f;max-width:920px}}
table{{width:100%;border-collapse:collapse;background:var(--paper);border:1px solid var(--line);border-radius:8px;overflow:hidden;font-size:13.5px;margin:12px 0}}
th,td{{padding:8px 10px;border-bottom:1px solid var(--line);text-align:left}}th{{background:var(--head);font-weight:700;font-size:12.5px}}
td.num,th.num{{text-align:right;font-variant-numeric:tabular-nums}}
.warn{{background:var(--warnbg);border:1px solid var(--warnln);border-left:5px solid var(--warnln);border-radius:8px;padding:12px 16px;margin:16px 0;color:var(--warnink)}}
code{{background:#eef2f7;border:1px solid var(--line);border-radius:5px;padding:1px 6px;font-size:12px}}
</style></head><body><main>
<h1>Score rankings and win/loss dynamics of the selected trades</h1>
<p class="sub">Requested GNB portfolio selection (train &le; Y&minus;2, thresholds from Y&minus;1 validation, test rows with score &ge; q90) &middot; dynamics from {n_paths} trades with full 20-session price paths</p>
<h2>1 &middot; Bands and score values per year</h2>
<p>GNB "scores" are predicted probabilities. GaussianNB is known to be OVERCONFIDENT: correlated features multiply their evidence, pushing probabilities toward 0/1, so absolute values near 100% do not mean near-certainty — only the RANKING is meaningful. Saturation among selected trades: {pct(sat['share_score_ge_0_99'])} score &ge; 0.99, {pct(sat['share_score_ge_0_999'])} &ge; 0.999, {pct(sat['share_score_ge_1_minus_1e_12'])} at float 1.0 ({sat['n_exactly_1']} trades exactly 1.0). {pct(sat['share_q95_plus'])} of selected trades are in the &ge; q95 band.</p>
<table><thead><tr><th>Year</th><th>Band</th><th class="num">n</th><th class="num">val q90</th><th class="num">val q95</th>
<th class="num">score min</th><th class="num">median</th><th class="num">max</th></tr></thead><tbody>{yr_rows}</tbody></table>
<h2>2 &middot; Does a higher band/score pick better trades?</h2>
<p>Spearman rank correlation of score vs 20d SPY-excess within the selected set: <b>{corr['spearman_score_vs_excess']:.3f}</b> (n={corr['n']}).</p>
<table><thead><tr><th>Band</th><th class="num">n</th><th class="num">Win rate (excess)</th><th class="num">Mean excess</th>
<th class="num">Win rate (raw)</th><th class="num">Mean raw</th></tr></thead><tbody>{band_rows}</tbody></table>
<h2>3 &middot; Winners: gradual or spikes? Losers: gradual or spike-then-fade?</h2>
<p><b>Spike share</b> = the single most helpful day's share of a winner's net move (most harmful day's share of a loser's). A perfectly gradual 20-day move gives 5%; a one-day move gives ~100% (&gt;100% means the best day exceeded the whole net move and other days gave some back). <b>Peak &ge; +2%</b> asks whether losers were meaningfully up at some point before ending down.</p>
<table><thead><tr><th>Group</th><th class="num">n</th><th class="num">Median spike share</th><th class="num">% &ge; 50%</th><th class="num">% &ge; 100%</th>
<th class="num">Median up-day share</th><th class="num">Median 20d raw</th><th class="num">% peaked &ge; +2%</th><th class="num">Median peak session</th><th class="num">% dipped &le; &minus;2%</th></tr></thead>
<tbody>{spike_rows}</tbody></table>
<div class="warn"><b>Read with care.</b> Selected signals, not filled orders (fills are the cash-constrained subset). Winner/loser by the trade's own raw 20-session return; the SPY-excess label is shown beside it. GNB probabilities are uncalibrated, so scores should be read as ranks. This is descriptive retrospective evidence and holding windows overlap.</div>
<p class="sub">Source: <code>ml/traded_score_spike_analysis.py</code>. Data: <code>traded_scores_by_year.csv</code>, <code>traded_band_outcomes.csv</code>, <code>traded_spike_summary.csv</code>, per-trade rows in <code>traded_per_trade.csv</code>.</p>
</main></body></html>"""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Score bands, saturation, and win/loss dynamics of selected trades.")
    parser.add_argument("--db-path", default="data/ptr.db")
    parser.add_argument("--historical-table", default="ml_baseline_events_spycandidate")
    parser.add_argument("--live-table", default="ml_live_events_spyclean")
    parser.add_argument("--start-test-year", type=int, default=2020)
    parser.add_argument("--end-test-year", type=int, default=2025)
    parser.add_argument("--top-tickers", type=int, default=100)
    parser.add_argument("--top-names", type=int, default=50)
    parser.add_argument("--variant", default="baseline", choices=("baseline", "log1p"))
    parser.add_argument("--output-dir", default="generated_results/traded_score_spikes")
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
    by_year, sat = score_summary(sel)
    bands, corr = band_outcomes(sel)

    start_date = sel["entry_date"].min()
    end_date = sel["entry_date"].max() + pd.Timedelta(days=HOLD * 2 + 45)
    historical_tickers = sorted(
        sel[sel["row_source"].ne("live_pipeline")]["ticker_normalized"].dropna().unique().tolist()
    )
    live_security_ids = (
        sel[sel["row_source"].eq("live_pipeline")]["security_id"].dropna().astype(int).unique().tolist()
        if "security_id" in sel.columns
        else []
    )
    prices = load_prices(
        args.db_path, historical_tickers=historical_tickers, live_security_ids=live_security_ids,
        start_date=start_date, end_date=end_date,
    )
    price_lookup = build_price_lookup(prices)
    paths = build_paths(sel, price_lookup)
    spikes = summarize_spikes(paths)

    by_year.to_csv(out / "traded_scores_by_year.csv", index=False)
    bands.to_csv(out / "traded_band_outcomes.csv", index=False)
    spikes.to_csv(out / "traded_spike_summary.csv", index=False)
    paths.to_csv(out / "traded_per_trade.csv", index=False)
    (out / "traded_score_spikes.html").write_text(
        build_html(by_year, sat, bands, corr, spikes, n_paths=int(len(paths))), encoding="utf-8"
    )

    print(json.dumps({
        "selected_trades": int(len(sel)),
        "paths_with_full_hold": int(len(paths)),
        "saturation": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in sat.items()},
        "band_outcomes": bands.round(4).to_dict("records"),
        **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in corr.items()},
        "spike_summary": spikes.round(4).to_dict("records"),
        "output_dir": str(out),
    }, indent=2))


if __name__ == "__main__":
    main()
