"""Draft portfolio comparison: plain log1p GNB versus duplicated earnings flag.

Retrospective diagnostic over the requested test years. Both setups use their own prior-validation
q90/q95 thresholds, then share the same fixed-capital execution assumptions and
yearly calendar. The only intended model difference is two identical copies of
``earnings_window_projected`` in the second setup's Gaussian NB matrix.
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
    attach_projected_earnings_flag,
    build_earnings_gnb_design_matrices,
    load_earnings_event_dates,
)
from ml_core.models import score_model
from ml_core.portfolio import (
    build_price_lookup,
    compute_risk_metrics,
    load_prices,
    load_spy_prices,
    simulate_orders_with_capacity,
    spy_monthly_dca_return,
    spy_trade_matched_return,
)
from portfolio_cost_capacity_sweep import build_intents

TARGET_COL = "label_excess_20d"
SETUPS = {
    "log1p_control": 0,
    "log1p_earn_dup2": 2,
}
TRAINING_PROTOCOLS = ("y2_validation", "expanding_refit")
CAPITAL = 12_000.0
HOLD_DAYS = 20
COST_BPS = 5.0
FLAT_FEE = 1.0
CAPACITY_MODE = "baseline"


def apply_notional_multiplier(
    intents: pd.DataFrame,
    multiplier: float,
) -> pd.DataFrame:
    """Scale both score-band notionals without changing signals or thresholds."""
    if not np.isfinite(multiplier) or multiplier <= 0:
        raise ValueError("notional multiplier must be finite and positive")
    out = intents.copy()
    out["notional"] = pd.to_numeric(out["notional"], errors="raise") * multiplier
    out["notional_multiplier"] = float(multiplier)
    return out


def fit_and_threshold_frames(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    *,
    training_protocol: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return model-fit rows and the prior-year score-reference rows."""
    if training_protocol == "y2_validation":
        return train, validation
    if training_protocol == "expanding_refit":
        return pd.concat([train, validation], ignore_index=True), validation
    raise ValueError(f"unknown training protocol: {training_protocol}")


def select_trades(
    events: pd.DataFrame,
    *,
    start_test_year: int,
    end_test_year: int,
    top_tickers: int,
    top_names: int,
    training_protocol: str,
) -> pd.DataFrame:
    """Score both fixed setups and apply prior-validation q90/q95 thresholds."""
    selected = []
    for year in range(start_test_year, end_test_year + 1):
        split = split_year_with_buckets(
            events,
            year,
            top_tickers=top_tickers,
            top_names=top_names,
        )
        if split is None:
            continue
        train, validation, test = split
        fit, threshold_reference = fit_and_threshold_frames(
            train,
            validation,
            training_protocol=training_protocol,
        )
        for setup, copies in SETUPS.items():
            fit_x, reference_x, test_x, _ = build_earnings_gnb_design_matrices(
                fit,
                threshold_reference,
                test,
                include_flag=copies > 0,
                flag_copies=max(copies, 1),
            )
            model = GaussianNB().fit(
                fit_x,
                fit[TARGET_COL].to_numpy(dtype=int),
            )
            validation_scores = score_model(model, reference_x)
            test_scores = score_model(model, test_x)
            q90 = float(pd.Series(validation_scores).quantile(0.90))
            q95 = float(pd.Series(validation_scores).quantile(0.95))
            keep = np.asarray(test_scores) >= q90
            frame = test[keep].copy()
            frame["score"] = np.asarray(test_scores)[keep]
            frame["band"] = np.where(frame["score"] >= q95, "q95_plus", "q90_95")
            frame["test_year"] = int(year)
            frame["setup"] = setup
            frame["val_q90"] = q90
            frame["val_q95"] = q95
            frame["training_protocol"] = training_protocol
            frame["training_end_year"] = (
                int(year) - 1 if training_protocol == "expanding_refit" else int(year) - 2
            )
            frame["threshold_reference_year"] = int(year) - 1
            selected.append(frame)
    if not selected:
        raise SystemExit("no selected trades produced")
    return pd.concat(selected, ignore_index=True)


def run_portfolios(
    intents: pd.DataFrame,
    price_lookup: dict,
    *,
    db_path: str,
) -> pd.DataFrame:
    """Run both setups on a common calendar within each test year."""
    rows = []
    for year, year_all in intents.groupby("test_year"):
        start = year_all["entry_date"].min()
        end = year_all["entry_date"].max() + pd.Timedelta(days=90)
        spy = load_spy_prices(db_path, start, end)
        if spy.empty:
            continue
        spy_year = load_spy_prices(
            db_path,
            pd.Timestamp(year=int(year), month=1, day=1),
            pd.Timestamp(year=int(year), month=12, day=31),
        )
        dca_return = spy_monthly_dca_return(spy_year, capital=CAPITAL)
        for setup in SETUPS:
            setup_intents = year_all[year_all["setup"].eq(setup)]
            equity, stats, fills = simulate_orders_with_capacity(
                setup_intents,
                price_lookup,
                spy.index,
                capital=CAPITAL,
                hold_days=HOLD_DAYS,
                cost_bps=COST_BPS,
                flat_fee=FLAT_FEE,
                capacity_mode=CAPACITY_MODE,
            )
            risk = compute_risk_metrics(equity, benchmark_prices=spy)
            total_return = float(equity["equity"].iloc[-1] / CAPITAL - 1.0)
            matched_return, matched_orders = spy_trade_matched_return(
                spy=spy,
                filled_orders=fills,
                capital=CAPITAL,
                cost_bps=COST_BPS,
                flat_fee=FLAT_FEE,
            )
            rows.append(
                {
                    "test_year": int(year),
                    "setup": setup,
                    "training_protocol": str(setup_intents["training_protocol"].iloc[0]),
                    "training_end_year": int(setup_intents["training_end_year"].iloc[0]),
                    "threshold_reference_year": int(
                        setup_intents["threshold_reference_year"].iloc[0]
                    ),
                    "signals": int(len(setup_intents)),
                    "filled": int(stats["filled"]),
                    "dropped_cash": int(stats["dropped_cash"]),
                    "captured_signal_share": stats["filled"]
                    / max(stats["filled"] + stats["dropped_cash"], 1),
                    "absolute_profit_eur": float(equity["equity"].iloc[-1] - CAPITAL),
                    "total_return": total_return,
                    "spy_monthly_dca_return": dca_return,
                    "excess_vs_monthly_spy": total_return - dca_return,
                    "spy_trade_matched_return": matched_return,
                    "excess_vs_trade_matched_spy": total_return - matched_return,
                    "spy_trade_matched_orders": int(matched_orders),
                    "sharpe": risk["sharpe"],
                    "max_drawdown": risk["max_drawdown"],
                    "information_ratio": risk["information_ratio"],
                    "avg_open_positions": float(equity["open_positions"].mean()),
                }
            )
    return pd.DataFrame(rows)


def summarize(cells: pd.DataFrame) -> pd.DataFrame:
    """Means over complete years, with direct deltas versus control."""
    full = cells[cells["test_year"] < 2026]
    summary = (
        full.groupby("setup")
        .agg(
            years=("test_year", "nunique"),
            mean_profit_eur=("absolute_profit_eur", "mean"),
            mean_return=("total_return", "mean"),
            mean_excess_monthly_spy=("excess_vs_monthly_spy", "mean"),
            mean_sharpe=("sharpe", "mean"),
            worst_drawdown=("max_drawdown", "min"),
            mean_information_ratio=("information_ratio", "mean"),
            positive_years=("total_return", lambda s: int((s > 0).sum())),
            fills=("filled", "sum"),
            drops=("dropped_cash", "sum"),
        )
        .reset_index()
    )
    multiplier = (
        float(cells["notional_multiplier"].iloc[0])
        if "notional_multiplier" in cells.columns and not cells.empty
        else 1.0
    )
    summary.insert(1, "notional_multiplier", multiplier)
    control = summary[summary["setup"].eq("log1p_control")]
    if control.empty:
        raise ValueError("control setup missing from portfolio summary")
    control_row = control.iloc[0]
    summary["delta_mean_return_vs_control"] = (
        summary["mean_return"] - control_row["mean_return"]
    )
    summary["delta_mean_sharpe_vs_control"] = (
        summary["mean_sharpe"] - control_row["mean_sharpe"]
    )
    return summary


def build_html(
    summary: pd.DataFrame,
    cells: pd.DataFrame,
    *,
    notional_multiplier: float,
    training_protocol: str,
    start_test_year: int,
    end_test_year: int,
) -> str:
    def pct(value, digits=2):
        return "" if pd.isna(value) else f"{value * 100:.{digits}f}%"

    summary_rows = "".join(
        f"<tr><td>{r.setup}</td><td class='num'>{r.mean_profit_eur:,.0f}</td>"
        f"<td class='num'>{pct(r.mean_return)}</td>"
        f"<td class='num'>{pct(r.mean_excess_monthly_spy)}</td>"
        f"<td class='num'>{r.mean_sharpe:.3f}</td>"
        f"<td class='num'>{r.delta_mean_sharpe_vs_control:+.3f}</td>"
        f"<td class='num'>{pct(r.worst_drawdown)}</td>"
        f"<td class='num'>{r.mean_information_ratio:.3f}</td>"
        f"<td class='num'>{int(r.fills)}</td><td class='num'>{int(r.drops)}</td></tr>"
        for r in summary.itertuples(index=False)
    )
    yearly_rows = "".join(
        f"<tr><td>{r.test_year}</td><td>{r.setup}</td>"
        f"<td class='num'>{int(r.signals)}</td><td class='num'>{int(r.filled)}</td>"
        f"<td class='num'>{pct(r.total_return)}</td>"
        f"<td class='num'>{pct(r.excess_vs_monthly_spy)}</td>"
        f"<td class='num'>{r.sharpe:.3f}</td>"
        f"<td class='num'>{pct(r.max_drawdown)}</td></tr>"
        for r in cells.itertuples(index=False)
    )
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Earnings duplication portfolio comparison</title><style>
:root{{--bg:#f4f6f9;--paper:#fff;--ink:#16212b;--muted:#5b6b7b;--line:#dce3ec;--head:#eef2f7;--warn:#fff4dd}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--ink);font-family:"Segoe UI",Arial,sans-serif;line-height:1.5}}
main{{max-width:1080px;margin:auto;padding:32px 22px 60px}}h1{{font-size:25px;margin:0}}h2{{font-size:18px;margin:26px 0 8px}}
.sub{{color:var(--muted)}}table{{width:100%;border-collapse:collapse;background:var(--paper);font-size:13px}}
th,td{{padding:8px 9px;border:1px solid var(--line);text-align:left}}th{{background:var(--head)}}td.num,th.num{{text-align:right;font-variant-numeric:tabular-nums}}
.warn{{background:var(--warn);border-left:5px solid #c69b39;padding:12px 15px;margin:16px 0}}
code{{background:#eef2f7;padding:2px 5px;border-radius:4px}}</style></head><body><main>
<h1>Does duplicating the projected earnings flag improve portfolio risk?</h1>
<p class="sub">Plain log1p GNB versus two identical earnings-flag columns &middot; test years {start_test_year}&ndash;{end_test_year} &middot; training protocol <code>{training_protocol}</code></p>
<div class="warn"><b>Draft retrospective diagnostic.</b> EUR 12,000 capital; EUR {250 * notional_multiplier:,.0f}/{500 * notional_multiplier:,.0f} score bands ({notional_multiplier:g}&times; standard notionals); 20-session hold; 5 bps + EUR 1 per side; cash-unavailable signals dropped. Under <code>expanding_refit</code>, test year Y is fit through Y-1 and Y-1 is reused as an in-sample score-distribution reference for q90/q95; no test-year labels or returns enter either step. Both setups use a common calendar per year. Duplication intentionally violates GNB independence and was proposed after viewing later results.</div>
<h2>Summary</h2><table><thead><tr><th>Setup</th><th class="num">Mean profit EUR</th><th class="num">Mean return</th><th class="num">Excess vs monthly SPY</th><th class="num">Mean Sharpe</th><th class="num">&Delta; Sharpe</th><th class="num">Worst DD</th><th class="num">Mean IR</th><th class="num">Fills</th><th class="num">Cash drops</th></tr></thead><tbody>{summary_rows}</tbody></table>
<h2>Yearly results</h2><table><thead><tr><th>Year</th><th>Setup</th><th class="num">Signals</th><th class="num">Fills</th><th class="num">Return</th><th class="num">Excess vs monthly SPY</th><th class="num">Sharpe</th><th class="num">Max DD</th></tr></thead><tbody>{yearly_rows}</tbody></table>
<p class="sub">Source: <code>ml/earnings_dup2_portfolio_comparison.py</code>. Data: <code>portfolio_cells.csv</code> and <code>portfolio_summary.csv</code>.</p>
</main></body></html>"""


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Control vs earnings-dup2 portfolio comparison.")
    parser.add_argument("--db-path", default="data/ptr.db")
    parser.add_argument("--historical-table", default="ml_baseline_events_spycandidate")
    parser.add_argument("--live-table", default="ml_live_events_spyclean")
    parser.add_argument("--events-csv", default="data/processed/edgar_earnings_events.csv")
    parser.add_argument("--start-test-year", type=int, default=2020)
    parser.add_argument("--end-test-year", type=int, default=2025)
    parser.add_argument("--top-tickers", type=int, default=100)
    parser.add_argument("--top-names", type=int, default=50)
    parser.add_argument(
        "--training-protocol",
        choices=TRAINING_PROTOCOLS,
        default="y2_validation",
        help="Use the original Y-2 fit or refit through Y-1 before testing Y.",
    )
    parser.add_argument(
        "--notional-multiplier",
        type=float,
        default=1.0,
        help="Scale both EUR 250/500 score-band notionals (for example 2).",
    )
    parser.add_argument(
        "--output-dir",
        default="generated_results/earnings_dup2_portfolio",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if not np.isfinite(args.notional_multiplier) or args.notional_multiplier <= 0:
        raise SystemExit("--notional-multiplier must be finite and positive")
    output = Path(args.output_dir)
    if output.exists() and any(output.iterdir()):
        raise SystemExit(f"refusing to overwrite non-empty result directory: {output}")
    output.mkdir(parents=True, exist_ok=True)

    events = load_combined_events(
        SimpleNamespace(
            db_path=args.db_path,
            historical_table=args.historical_table,
            live_table=args.live_table,
        )
    )
    events = events[events["entry_date"].notna() & events["exit_date"].notna()].copy()
    events["entry_date"] = pd.to_datetime(events["entry_date"])
    events["exit_date"] = pd.to_datetime(events["exit_date"])
    events = attach_projected_earnings_flag(
        events,
        load_earnings_event_dates(args.events_csv),
    )
    selected = select_trades(
        events,
        start_test_year=args.start_test_year,
        end_test_year=args.end_test_year,
        top_tickers=args.top_tickers,
        top_names=args.top_names,
        training_protocol=args.training_protocol,
    )
    intent_frames = []
    for setup, frame in selected.groupby("setup"):
        setup_intents = build_intents(frame)
        setup_intents["setup"] = setup
        metadata = frame.drop_duplicates("test_year").set_index("test_year")
        setup_intents["training_protocol"] = setup_intents["test_year"].map(
            metadata["training_protocol"]
        )
        setup_intents["training_end_year"] = setup_intents["test_year"].map(
            metadata["training_end_year"]
        )
        setup_intents["threshold_reference_year"] = setup_intents["test_year"].map(
            metadata["threshold_reference_year"]
        )
        intent_frames.append(
            apply_notional_multiplier(setup_intents, args.notional_multiplier)
        )
    intents = pd.concat(intent_frames, ignore_index=True)

    start = selected["entry_date"].min()
    end = selected["entry_date"].max() + pd.Timedelta(days=120)
    historical_tickers = sorted(
        selected[selected["row_source"].ne("live_pipeline")]["ticker_normalized"]
        .dropna()
        .unique()
        .tolist()
    )
    live_ids = (
        selected[selected["row_source"].eq("live_pipeline")]["security_id"]
        .dropna()
        .astype(int)
        .unique()
        .tolist()
        if "security_id" in selected.columns
        else []
    )
    prices = load_prices(
        args.db_path,
        historical_tickers=historical_tickers,
        live_security_ids=live_ids,
        start_date=start,
        end_date=end,
    )
    cells = run_portfolios(
        intents,
        build_price_lookup(prices),
        db_path=args.db_path,
    )
    cells["notional_multiplier"] = float(args.notional_multiplier)
    summary = summarize(cells)
    cells.to_csv(output / "portfolio_cells.csv", index=False)
    summary.to_csv(output / "portfolio_summary.csv", index=False)
    (output / "earnings_dup2_portfolio.html").write_text(
        build_html(
            summary,
            cells,
            notional_multiplier=args.notional_multiplier,
            training_protocol=args.training_protocol,
            start_test_year=args.start_test_year,
            end_test_year=args.end_test_year,
        ),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "summary_2022_2025": summary.round(4).to_dict("records"),
                "notional_multiplier": args.notional_multiplier,
                "training_protocol": args.training_protocol,
                "output_dir": str(output),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
