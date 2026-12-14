"""Factor regression of the proposed plain GNB selections (Carhart four factor).

Question: how much of the strategy's return do common factor exposures
(market, size, value, momentum) explain, and how much remains as alpha from
selection? Requested by the supervisor as the multi factor regression check.

Canonical inputs:

- historical: ``ml_baseline_events_spycandidate``
- live: ``ml_live_events_spyclean``
- VIX: ``market_vix_daily_cboe``
- active feature variant: ``exact_trade_size_sector_unknown``
- factors: the Kenneth French daily library files fetched by
  ``ml/fetch_french_factors.py`` into ``data/external/``.

Protocol: for each test year, fixed plain GNB is fitted through Y minus 2 and
the q90/q95 thresholds come from Y minus 1 (the portfolio compatible rule via
``select_traded``). Two return series are built from those selections:

1. ``calendar_time``: an equal weight calendar time portfolio. Each pick
   enters at the first close after its entry date and contributes twenty
   sessions of close to close returns; the daily return is the mean over
   active positions. This is the standard construction for overlapping event
   windows.
2. ``funded_book``: one continuous EUR 12,000 next close book with EUR
   500/1,000 tickets and zero transaction costs. It applies each year's frozen
   thresholds as signals arrive, carries cash between years, and includes cash
   drag. This continuous series is suitable for a time series regression but
   is distinct from the headline annual reset comparison.

Each series' risk free excess return is regressed on CAPM, Fama French three
factor, and Carhart four factor specifications with Newey West standard
errors, over the complete window, excluding 2020, and on monthly arithmetic
sums. This is a descriptive ex post decomposition of retrospective
development period returns; it selects nothing and changes no default.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from ml_core.data_canon import (
    CANONICAL_ACTIVE_FEATURE_VARIANT,
    CANONICAL_SAME_CLOSE_TABLES,
    CANONICAL_VIX_TABLE,
    run_stamp,
    write_run_stamp,
)
from ml_core.datasets import load_combined_events
from ml_core.factor_model import (
    aggregate_monthly_sums,
    build_calendar_time_returns,
    funded_returns_during_strategy,
    load_factor_series,
    run_factor_regressions,
)
from ml_core.portfolio import (
    build_price_lookup,
    load_prices,
    load_spy_prices,
    price_key,
    simulate_orders_with_capacity,
)
from portfolio_cost_capacity_sweep import build_intents
from traded_score_spike_analysis import select_traded

HOLD_SESSIONS = 20
MONTHS_PER_YEAR = 12.0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--db-path", default="data/ptr.db")
    parser.add_argument(
        "--historical-table", default=CANONICAL_SAME_CLOSE_TABLES["historical"]
    )
    parser.add_argument(
        "--live-table", default=CANONICAL_SAME_CLOSE_TABLES["live"]
    )
    parser.add_argument("--vix-table", default=CANONICAL_VIX_TABLE)
    parser.add_argument(
        "--active-feature-variant", default=CANONICAL_ACTIVE_FEATURE_VARIANT
    )
    parser.add_argument("--variant", default="baseline")
    parser.add_argument("--start-test-year", type=int, default=2020)
    parser.add_argument("--end-test-year", type=int, default=2025)
    parser.add_argument("--top-tickers", type=int, default=100)
    parser.add_argument("--top-names", type=int, default=50)
    parser.add_argument("--capital", type=float, default=12000.0)
    parser.add_argument("--p90-notional", type=float, default=500.0)
    parser.add_argument("--p95-notional", type=float, default=1000.0)
    parser.add_argument(
        "--factors-csv",
        type=Path,
        default=Path("data/external/F-F_Research_Data_Factors_daily.CSV"),
    )
    parser.add_argument(
        "--momentum-csv",
        type=Path,
        default=Path("data/external/F-F_Momentum_Factor_daily.CSV"),
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser


def _require_factor_files(args: argparse.Namespace) -> None:
    missing = [str(p) for p in (args.factors_csv, args.momentum_csv) if not p.exists()]
    if missing:
        raise SystemExit(
            "missing factor files: "
            + ", ".join(missing)
            + ". Run ml/fetch_french_factors.py first (it downloads the "
            "official Kenneth French daily files)."
        )


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def funded_book_daily_returns(
    selected: pd.DataFrame,
    price_lookup: dict,
    *,
    db_path: str,
    capital: float,
    p90_notional: float,
    p95_notional: float,
) -> tuple[pd.Series, dict[str, object]]:
    """Daily returns of one continuous zero cost funded book.

    The calendar includes slack so every stock exit can be processed. Returned
    returns are trimmed to the first active position through the final sale,
    so data-loading buffer days cannot alter the regression.
    """
    intents = build_intents(
        selected, p90_notional=p90_notional, p95_notional=p95_notional
    )
    start = intents["entry_date"].min()
    end = intents["entry_date"].max() + pd.Timedelta(
        days=HOLD_SESSIONS * 4 + 30
    )
    calendar = load_spy_prices(db_path, start, end).index
    if len(calendar) == 0:
        raise ValueError("no SPY calendar sessions for the funded regression")
    equity, simulator_stats, fills = simulate_orders_with_capacity(
        intents,
        price_lookup,
        calendar,
        capital=capital,
        hold_days=HOLD_SESSIONS,
        cost_bps=0.0,
        flat_fee=0.0,
        capacity_mode="baseline",
    )
    returns = funded_returns_during_strategy(equity)
    stats: dict[str, object] = {
        **simulator_stats,
        "return_days": int(len(returns)),
        "first_return_date": str(returns.index.min().date()),
        "last_return_date": str(returns.index.max().date()),
        "construction": "one continuous book; no annual capital reset",
    }
    if len(fills) != int(simulator_stats["filled"]):
        raise AssertionError("funded fill records do not match simulator count")
    return returns, stats


def regression_bundle(
    returns: pd.Series,
    factors: pd.DataFrame,
    *,
    series_label: str,
    exclude_year: int = 2020,
) -> pd.DataFrame:
    """Full window daily, excluding one year daily, and monthly sum rows."""
    parts = [
        run_factor_regressions(
            returns,
            factors,
            series_label=series_label,
            window_label="complete_window",
        )
    ]
    without_year = returns[returns.index.year != exclude_year]
    parts.append(
        run_factor_regressions(
            without_year,
            factors,
            series_label=series_label,
            window_label=f"excluding_{exclude_year}",
        )
    )
    monthly_returns, monthly_factors = aggregate_monthly_sums(returns, factors)
    parts.append(
        run_factor_regressions(
            monthly_returns,
            monthly_factors,
            series_label=series_label,
            window_label="complete_window",
            frequency_label="monthly_sum",
            trading_periods_per_year=MONTHS_PER_YEAR,
            lags=3,
        )
    )
    return pd.concat(parts, ignore_index=True)


def _fmt(value: object, *, pct: bool = False, digits: int = 2) -> str:
    number = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    if pd.isna(number):
        return ""
    if pct:
        return f"{float(number) * 100:.{digits}f}%"
    return f"{float(number):.{digits}f}"


def _summary_table(frame: pd.DataFrame) -> str:
    columns = [
        ("window", "Window", None),
        ("frequency", "Frequency", None),
        ("specification", "Specification", None),
        ("nobs", "Obs.", None),
        ("alpha_annualized", "Alpha (annualized)", "pct"),
        ("alpha_t_unadjusted", "Alpha t (unadj.)", "num"),
        ("beta_mkt_rf", "Market beta", "num"),
        ("beta_smb", "SMB", "num"),
        ("beta_hml", "HML", "num"),
        ("beta_mom", "MOM", "num"),
        ("r_squared", "R squared", "num"),
    ]
    head = "".join(f"<th>{label}</th>" for _key, label, _kind in columns)
    body_rows = []
    for row in frame.itertuples(index=False):
        cells = []
        for key, _label, kind in columns:
            value = getattr(row, key, None)
            if kind == "pct":
                cells.append(f"<td>{_fmt(value, pct=True)}</td>")
            elif kind == "num":
                cells.append(f"<td>{_fmt(value)}</td>")
            else:
                cells.append(f"<td>{html.escape(str(value))}</td>")
        body_rows.append(f"<tr>{''.join(cells)}</tr>")
    return (
        f"<table><thead><tr>{head}</tr></thead>"
        f"<tbody>{''.join(body_rows)}</tbody></table>"
    )


def render_html(summary: pd.DataFrame, stats: dict) -> str:
    calendar_rows = summary[summary["series"].eq("calendar_time")]
    funded_rows = summary[summary["series"].eq("funded_book")]
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>Factor regression of the proposed GNB selections</title>
<style>
body{{font-family:Arial,sans-serif;background:#f4f6f8;color:#10233f;margin:0}}
main{{max-width:1250px;margin:auto;padding:30px}} section{{background:#fff;
border:1px solid #d7e0e8;padding:20px;margin:18px 0}} p,li{{line-height:1.5}}
.note{{border-left:5px solid #13795b;background:#eaf6f1;padding:13px 17px}}
.warn{{border-left-color:#b66b00;background:#fff4df}} table{{width:100%;
border-collapse:collapse;font-size:12px}} th{{background:#e8edf3}} th,td{{
padding:7px;border-bottom:1px solid #d8e0e8;text-align:right}}
th:first-child,td:first-child{{text-align:left}} code{{background:#edf1f5;
padding:2px 4px}}
</style></head><body><main>
<h1>How much of the return do common factors explain?</h1>
<div class="note"><b>What this page shows.</b> We regress the strategy's
daily risk free excess return on standard factor returns: the market
(Mkt&nbsp;RF), size (SMB), value (HML), and momentum (MOM) series from the
Kenneth French data library. The intercept (alpha) is the average return the
factors do not explain; the slopes (betas) measure exposure to each factor.
The thesis reports SPY excess elsewhere; a factor regression uses risk free
excess by convention, so the numbers are related but not identical.</div>
<section><h2>Calendar time selection portfolio</h2>
<p>Each selected disclosure enters an equal weight portfolio at the first
close after its entry date and stays for twenty sessions, the standard
calendar time treatment of overlapping event windows. Days without an active
position are excluded.</p>
{_summary_table(calendar_rows)}</section>
<section><h2>Continuous funded EUR 12,000 book (zero costs)</h2>
<p>The same selections run through one continuous next close book with
EUR 500/1,000 tickets and no transaction costs. Cash and profits carry between
years, and the return series ends with the final sale rather than the price
loading buffer. This differs from the headline annual reset comparison.</p>
{_summary_table(funded_rows)}</section>
<section><h2>Construction counts</h2>
<pre>{html.escape(json.dumps(stats, indent=2))}</pre></section>
<div class="note warn"><b>Limits.</b> These are retrospective development
period returns; the regression decomposes them but does not validate them out
of sample. Alpha t statistics are unadjusted for the research search that
produced the strategy. Annualized alpha multiplies the per period alpha by
252 (daily) or 12 (monthly sums); monthly rows aggregate daily returns by
arithmetic sums and are an approximation. The funded book is simulated
without transaction costs; costs are a separate sensitivity in the thesis.
</div>
</main></body></html>"""


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise SystemExit(
            f"refusing to overwrite non-empty result directory: {args.output_dir}"
        )
    _require_factor_files(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    factors = load_factor_series(args.factors_csv, args.momentum_csv)

    events = load_combined_events(
        SimpleNamespace(
            db_path=args.db_path,
            historical_table=args.historical_table,
            live_table=args.live_table,
            vix_table=args.vix_table,
            active_feature_variant=args.active_feature_variant,
        )
    )
    events = events[events["entry_date"].notna()].copy()
    events["entry_date"] = pd.to_datetime(events["entry_date"], errors="raise")
    selected = select_traded(
        events,
        start_test_year=args.start_test_year,
        end_test_year=args.end_test_year,
        top_tickers=args.top_tickers,
        top_names=args.top_names,
        variant=args.variant,
    )
    selected["price_key"] = [price_key(row) for _index, row in selected.iterrows()]

    start_date = pd.Timestamp(selected["entry_date"].min())
    end_date = pd.Timestamp(selected["entry_date"].max()) + pd.Timedelta(days=120)
    historical_tickers = sorted(
        selected.loc[
            selected["row_source"].ne("live_pipeline"), "ticker_normalized"
        ]
        .dropna()
        .unique()
        .tolist()
    )
    live_security_ids = (
        selected.loc[
            selected["row_source"].eq("live_pipeline"), "security_id"
        ]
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
        live_security_ids=live_security_ids,
        start_date=start_date,
        end_date=end_date,
    )
    price_lookup = build_price_lookup(prices)

    calendar_returns, active_positions, calendar_stats = (
        build_calendar_time_returns(
            selected, price_lookup, hold_days=HOLD_SESSIONS
        )
    )
    funded_returns, funded_stats = funded_book_daily_returns(
        selected,
        price_lookup,
        db_path=args.db_path,
        capital=args.capital,
        p90_notional=args.p90_notional,
        p95_notional=args.p95_notional,
    )

    summary = pd.concat(
        [
            regression_bundle(
                calendar_returns, factors, series_label="calendar_time"
            ),
            regression_bundle(
                funded_returns, factors, series_label="funded_book"
            ),
        ],
        ignore_index=True,
    )

    stats = {
        "selected_signals": int(len(selected)),
        "calendar_time": calendar_stats,
        "funded_book": funded_stats,
        "factor_coverage": {
            "first_date": str(factors.index.min().date()),
            "last_date": str(factors.index.max().date()),
            "days": int(len(factors)),
        },
    }

    calendar_daily = factors.join(
        calendar_returns.to_frame().join(active_positions), how="inner"
    )
    funded_daily = factors.join(funded_returns.to_frame(), how="inner")
    summary.to_csv(args.output_dir / "factor_regression_summary.csv", index=False)
    calendar_daily.to_csv(args.output_dir / "calendar_time_daily.csv")
    funded_daily.to_csv(args.output_dir / "funded_book_daily.csv")
    (args.output_dir / "factor_regression.html").write_text(
        render_html(summary, stats), encoding="utf-8"
    )
    write_run_stamp(
        args.output_dir / "run_config.json",
        run_stamp(
            tables={
                "historical": args.historical_table,
                "live": args.live_table,
                "vix": args.vix_table,
            },
            db_path=args.db_path,
            extra={
                "analysis": "Carhart factor regression, calendar time and funded book",
                "variant": args.variant,
                "active_feature_variant": args.active_feature_variant,
                "start_test_year": args.start_test_year,
                "end_test_year": args.end_test_year,
                "fit_rule": "train through Y-2; thresholds from Y-1; test Y once",
                "hold_sessions": HOLD_SESSIONS,
                "capital": args.capital,
                "p90_notional": args.p90_notional,
                "p95_notional": args.p95_notional,
                "funded_book_construction": (
                    "one continuous book with no annual capital reset; returns "
                    "trimmed through final sale"
                ),
                "funded_book_costs": "zero (costs are a separate sensitivity)",
                "factor_files": {
                    "factors_csv": str(args.factors_csv),
                    "factors_sha256": _file_sha256(args.factors_csv),
                    "momentum_csv": str(args.momentum_csv),
                    "momentum_sha256": _file_sha256(args.momentum_csv),
                },
                "regression": "OLS with Newey West errors; risk free excess",
                "warning": (
                    "descriptive ex post decomposition of retrospective "
                    "development period returns; alpha t statistics are "
                    "unadjusted for the research search"
                ),
                "stats": stats,
            },
        ),
    )
    print(
        json.dumps(
            {
                "output_dir": str(args.output_dir),
                "stats": stats,
                "summary": summary.to_dict("records"),
            },
            indent=2,
            default=str,
        )
    )


if __name__ == "__main__":
    main()
