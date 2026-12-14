"""Earnings in window attribution for the full test years 2020 to 2025.

Consumes data/processed/edgar_earnings_events.csv (from
fetch_edgar_earnings_dates.py) and answers, BEFORE any feature engineering:

1. What share of 20-session holds contain an earnings event (8-K item 2.02
   results release, or an original 10-Q/10-K filing)?
2. Do trades WITH an in-window event earn different excess / win rates than
   trades without — in the full labeled universe and in the selected top band?
3. THE MECHANISM TEST: winners are spike-driven (median best day = 62% of the
   move). Do the selected trades' best single days COINCIDE with earnings
   events? Reported against the chance baseline (event days / window length).

Attribution uses ACTUAL event dates. This is legitimate for explaining outcomes, but
a tradable feature must use projected dates from PAST filings only (that is
Slot 4's job, gated on this result). The analysis is descriptive and
retrospective.
"""
import argparse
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
from ml_core.portfolio import build_price_lookup, load_prices, price_key
from missed_winners_analysis import score_all_test_years

HOLD = 20


def load_earnings_events(path: str) -> dict[str, np.ndarray]:
    """Ticker -> sorted array of earnings-event dates (results 8-K + original
    10-Q/10-K; amendments excluded)."""
    df = pd.read_csv(path, dtype={"ticker": str})
    original = ~df["form"].astype(str).str.endswith("/A")
    keep = original & (
        (df["is_results_8k"] == 1) | df["form"].isin(["10-Q", "10-K"])
    )
    df = df[keep].copy()
    df["date"] = pd.to_datetime(df["filing_date"])
    return {t: np.sort(g["date"].unique()) for t, g in df.groupby(df["ticker"].str.upper())}


def flag_event_in_window(frame: pd.DataFrame, events: dict[str, np.ndarray]) -> pd.Series:
    entry = pd.to_datetime(frame["entry_date"]).to_numpy()
    exit_ = pd.to_datetime(frame["exit_date"]).to_numpy()
    tickers = frame["ticker_normalized"].astype(str).str.upper().to_numpy()
    out = np.zeros(len(frame), dtype=bool)
    for i, (t, a, b) in enumerate(zip(tickers, entry, exit_)):
        dates = events.get(t)
        if dates is None or pd.isna(a) or pd.isna(b):
            continue
        lo = np.searchsorted(dates, a, side="left")
        hi = np.searchsorted(dates, b, side="right")
        out[i] = hi > lo
    return pd.Series(out, index=frame.index)


def with_without_stats(frame: pd.DataFrame, flag: pd.Series, label: str) -> list[dict]:
    ex = pd.to_numeric(frame["excess_return_20d"], errors="coerce")
    rows = []
    for name, mask in (("with_event", flag), ("without_event", ~flag)):
        sub = ex[mask].dropna()
        if sub.empty:
            continue
        rows.append(
            {
                "subset": label,
                "group": name,
                "n": int(len(sub)),
                "share_of_subset": float(mask.mean()),
                "mean_excess": float(sub.mean()),
                "median_excess": float(sub.median()),
                "win_rate": float((sub > 0).mean()),
                "mean_abs_excess": float(sub.abs().mean()),
            }
        )
    return rows


def spike_day_match(selected: pd.DataFrame, price_lookup: dict, events: dict[str, np.ndarray]) -> pd.DataFrame:
    """For each selected trade with a full hold path: the date of its largest
    absolute daily move, and whether that date falls within +-1 session of an
    earnings event. Chance baseline per trade = event days in window / 20."""
    rows = []
    for _, r in selected.iterrows():
        series = price_lookup.get(price_key(r))
        if series is None:
            continue
        future = series[series.index > pd.Timestamp(r["entry_date"])]
        if len(future) <= HOLD:
            continue
        px = future.iloc[: HOLD + 1].to_numpy(dtype=float)
        dates = future.index[: HOLD + 1]
        logret = np.diff(np.log(px))
        k = int(np.argmax(np.abs(logret)))
        spike_date = dates[k + 1]
        tick = str(r["ticker_normalized"]).upper()
        ev = events.get(tick, np.array([], dtype="datetime64[ns]"))
        in_win = ev[(ev >= dates[0].to_datetime64()) & (ev <= dates[HOLD].to_datetime64())]
        matched = False
        chance_match_share = 0.0
        if in_win.size:
            idx = dates.searchsorted(in_win)
            spike_idx = k + 1
            matched = bool(np.any(np.abs(idx - spike_idx) <= 1))
            eligible_spike_days = {
                candidate
                for event_idx in idx
                for candidate in range(1, HOLD + 1)
                if abs(candidate - int(event_idx)) <= 1
            }
            chance_match_share = len(eligible_spike_days) / HOLD
        rows.append(
            {
                "test_year": r.get("test_year"),
                "ticker": tick,
                "winner": bool(pd.to_numeric(r.get("excess_return_20d"), errors="coerce") > 0),
                "has_event_in_window": bool(in_win.size > 0),
                "n_event_days_in_window": int(in_win.size),
                "spike_matches_event": matched,
                "chance_match_share": float(chance_match_share),
                "best_day_abs_logret": float(np.abs(logret[k])),
            }
        )
    return pd.DataFrame(rows)


def build_html(
    summary: pd.DataFrame,
    spike: pd.DataFrame,
    *,
    coverage_note: str,
    period_label: str,
    gnb_variant: str,
) -> str:
    def pct(v, d=1):
        return "" if pd.isna(v) else f"{v*100:.{d}f}%"

    srows = "".join(
        f"<tr><td>{r.subset}</td><td>{r.group}</td><td class='num'>{r.n}</td>"
        f"<td class='num'>{pct(r.share_of_subset)}</td><td class='num'>{r.mean_excess*100:+.2f}%</td>"
        f"<td class='num'>{r.median_excess*100:+.2f}%</td><td class='num'>{pct(r.win_rate)}</td>"
        f"<td class='num'>{pct(r.mean_abs_excess)}</td></tr>"
        for r in summary.itertuples(index=False)
    )
    if spike.empty:
        spike_block = "<p>No spike-match rows (missing prices or events).</p>"
    else:
        w = spike[spike.has_event_in_window]
        chance = float(w["chance_match_share"].mean()) if len(w) else float("nan")
        match_rate = float(w["spike_matches_event"].mean()) if len(w) else float("nan")
        winners = w[w.winner]
        spike_block = (
            f"<p>Selected trades with full hold paths: <b>{len(spike)}</b>; with an earnings event in-window: "
            f"<b>{len(w)}</b> ({pct(len(w)/max(len(spike),1))}). Among those, the trade's LARGEST daily move falls "
            f"within &plusmn;1 session of an event in <b>{pct(match_rate)}</b> of cases vs a &plusmn;1-session chance "
            f"baseline of <b>{pct(chance)}</b>. Winners only: {pct(float(winners['spike_matches_event'].mean()) if len(winners) else float('nan'))} "
            f"(n={len(winners)}).</p>"
        )
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Earnings-in-window attribution</title>
<style>
:root{{--bg:#f4f6f9;--paper:#fff;--ink:#16212b;--muted:#5b6b7b;--line:#dce3ec;--head:#eef2f7;--warnbg:#fdf3df;--warnln:#caa53d;--warnink:#5c4a18}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--ink);font-family:"Segoe UI",Roboto,Arial,sans-serif;line-height:1.5}}
main{{max-width:980px;margin:0 auto;padding:34px 22px 64px}}h1{{font-size:24px;margin:0 0 4px}}.sub{{color:var(--muted);margin:0 0 16px}}
h2{{font-size:18px;margin:26px 0 6px;padding-bottom:5px;border-bottom:2px solid var(--line)}}p{{color:#33414f;max-width:900px}}
table{{width:100%;border-collapse:collapse;background:var(--paper);border:1px solid var(--line);border-radius:8px;overflow:hidden;font-size:13px;margin:12px 0}}
th,td{{padding:7px 9px;border-bottom:1px solid var(--line);text-align:left}}th{{background:var(--head);font-weight:700;font-size:12px}}
td.num,th.num{{text-align:right;font-variant-numeric:tabular-nums}}
.warn{{background:var(--warnbg);border:1px solid var(--warnln);border-left:5px solid var(--warnln);border-radius:8px;padding:12px 16px;margin:16px 0;color:var(--warnink)}}
code{{background:#eef2f7;border:1px solid var(--line);border-radius:5px;padding:1px 5px;font-size:12px}}
</style></head><body><main>
<h1>Do earnings events inside the hold window drive the outcomes?</h1>
<p class="sub">Event = SEC 8-K item 2.02 (results release) or original 10-Q/10-K filing date, from EDGAR &middot; {coverage_note}</p>
<h2>Excess with vs without an in-window earnings event</h2>
<table><thead><tr><th>Subset</th><th>Group</th><th class="num">n</th><th class="num">Share</th>
<th class="num">Mean excess</th><th class="num">Median</th><th class="num">Win rate</th><th class="num">Mean |excess| (dispersion)</th></tr></thead>
<tbody>{srows}</tbody></table>
<h2>Mechanism test: do the biggest daily moves coincide with earnings dates?</h2>
{spike_block}
<div class="warn"><b>Read with care.</b> Attribution uses actual event dates. It can explain outcomes, but it is not a tradable
feature. A tradable feature must project dates from past filings only. Filing dates can lag the press release moment by a day;
the &plusmn;1 session tolerance absorbs most of that difference. The return windows overlap. The selected subset uses the fixed
GNB <code>{gnb_variant}</code> matrix and validation threshold protocol over {period_label}. These are retrospective development years.</div>
<p class="sub">Source: <code>ml/earnings_attribution.py</code>. Data: <code>earnings_attribution_summary.csv</code>, <code>earnings_spike_match.csv</code>.</p>
</main></body></html>"""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Earnings in window attribution.")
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
    parser.add_argument(
        "--gnb-variant",
        choices=("baseline", "log1p"),
        default="baseline",
    )
    parser.add_argument("--events-csv", default="data/processed/edgar_earnings_events.csv")
    parser.add_argument(
        "--output-dir",
        default="generated_results/earnings_attribution_2020_2025",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.end_test_year < args.start_test_year:
        raise SystemExit("end test year must not be earlier than start test year")
    period_label = f"{args.start_test_year} to {args.end_test_year}"
    out = Path(args.output_dir)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"refusing to overwrite non-empty result directory: {out}")
    out.mkdir(parents=True, exist_ok=True)

    events_map = load_earnings_events(args.events_csv)

    frame = load_combined_events(
        SimpleNamespace(
            db_path=args.db_path,
            historical_table=args.historical_table,
            live_table=args.live_table,
            vix_table=args.vix_table,
            active_feature_variant=args.active_feature_variant,
        )
    )
    frame = frame[frame["entry_date"].notna() & frame["exit_date"].notna()].copy()
    frame["entry_date"] = pd.to_datetime(frame["entry_date"])
    frame["exit_date"] = pd.to_datetime(frame["exit_date"])
    in_period = frame["year"].between(args.start_test_year, args.end_test_year)
    covered = frame["ticker_normalized"].astype(str).str.upper().isin(events_map.keys())
    period_frame = frame[in_period].copy()
    period_covered = covered[in_period]
    coverage_note = (
        f"EDGAR coverage: {period_covered.mean()*100:.1f}% of "
        f"{len(period_frame)} labeled trades from {period_label} "
        f"({period_frame['ticker_normalized'].nunique()} tickers)"
    )
    covered_frame = period_frame[period_covered].copy()

    flag_univ = flag_event_in_window(covered_frame, events_map)
    summary_rows = with_without_stats(
        covered_frame,
        flag_univ,
        f"universe_{args.start_test_year}_{args.end_test_year}",
    )

    # Preserve the frozen model decisions: score the complete event universe,
    # then restrict attribution to rows with EDGAR coverage. Filtering before
    # scoring would change training, score distributions, and q90 selection.
    scored = score_all_test_years(
        frame,
        start_test_year=args.start_test_year,
        end_test_year=args.end_test_year,
        top_tickers=100,
        top_names=50,
        variant=args.gnb_variant,
    )
    scored = scored[
        scored["ticker_normalized"].astype(str).str.upper().isin(events_map)
    ].copy()
    scored = scored[scored["exit_date"].notna()].copy()
    flag_scored = flag_event_in_window(scored, events_map)
    summary_rows += with_without_stats(
        scored[scored["selected"]],
        flag_scored[scored["selected"]],
        f"selected_{args.start_test_year}_{args.end_test_year}",
    )
    summary_rows += with_without_stats(
        scored[~scored["selected"]],
        flag_scored[~scored["selected"]],
        f"not_selected_{args.start_test_year}_{args.end_test_year}",
    )
    summary = pd.DataFrame(summary_rows)

    sel = scored[scored["selected"]].copy()
    start_date = sel["entry_date"].min()
    end_date = sel["entry_date"].max() + pd.Timedelta(days=HOLD * 2 + 45)
    historical_tickers = sorted(sel[sel["row_source"].ne("live_pipeline")]["ticker_normalized"].dropna().unique().tolist())
    live_ids = (
        sel[sel["row_source"].eq("live_pipeline")]["security_id"].dropna().astype(int).unique().tolist()
        if "security_id" in sel.columns else []
    )
    prices = load_prices(args.db_path, historical_tickers=historical_tickers, live_security_ids=live_ids,
                         start_date=start_date, end_date=end_date)
    price_lookup = build_price_lookup(prices)
    spike = spike_day_match(sel, price_lookup, events_map)

    summary.to_csv(out / "earnings_attribution_summary.csv", index=False)
    spike.to_csv(out / "earnings_spike_match.csv", index=False)
    (out / "earnings_attribution.html").write_text(
        build_html(
            summary,
            spike,
            coverage_note=coverage_note,
            period_label=period_label,
            gnb_variant=args.gnb_variant,
        ),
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
                "events_csv": args.events_csv,
                "selection_model": (
                    "gaussian_nb"
                    if args.gnb_variant == "baseline"
                    else f"gaussian_nb_{args.gnb_variant}"
                ),
                "gnb_variant": args.gnb_variant,
                "selection_threshold": "validation_year_q90",
            },
        ),
    )

    w = spike[spike.has_event_in_window] if not spike.empty else pd.DataFrame()
    print(json.dumps({
        "coverage_note": coverage_note,
        "summary": summary.round(4).to_dict("records"),
        "spike_trades": int(len(spike)),
        "spike_with_event": int(len(w)),
        "spike_match_rate": (round(float(w["spike_matches_event"].mean()), 4) if len(w) else None),
        "output_dir": str(out),
    }, indent=2))


if __name__ == "__main__":
    main()
