import argparse
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from ml_core.trade_size import parse_trade_size
# Point-in-time counting/scoring is shared with the combined-dataset enrichment
# in ml_core. This script computes the HISTORICAL table and groups politicians
# by the raw name (single source, consistent format); ml_core.datasets bridges
# the historical/live name formats via politician_name_key.
from ml_core.point_in_time import (  # noqa: F401  (re-exported for tests/scripts)
    POLITICIAN_SKILL_NEUTRAL_RATE,
    POLITICIAN_SKILL_SHRINKAGE,
    compute_politician_history,
    compute_ticker_prior_trades_1y,
)


SOURCE_TABLE = "ml_baseline_purchases"
PRICE_TABLE = "ml_baseline_prices_daily"
OUTPUT_TABLE = "ml_baseline_events"
MOMENTUM_WINDOWS = (5, 20, 60, 120)
MOMENTUM_SCORE_WEIGHTS = {
    5: 0.1,
    20: 0.4,
    60: 0.3,
    120: 0.2,
}


@dataclass(frozen=True)
class PriceLookup:
    dates: np.ndarray
    closes: np.ndarray


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build labeled ML baseline events from congressional trades")
    parser.add_argument("--db-path", default="data/ptr.db")
    parser.add_argument("--holding-days", type=int, default=20)
    parser.add_argument("--benchmark-ticker", default="SPY")
    parser.add_argument("--csv-out", default=None)
    parser.add_argument(
        "--entry-timing",
        choices=("same_close", "next_close"),
        default="same_close",
        help=(
            "same_close (default): enter at the close on/after filed_date. "
            "next_close: conservative variant, enter at the first close "
            "STRICTLY after filed_date (a filing published after hours could "
            "not be traded at that day's close)."
        ),
    )
    parser.add_argument(
        "--output-table",
        default=None,
        help="Override the output table (default ml_baseline_events; required "
        "to differ from the default when --entry-timing is next_close so the "
        "headline table is never overwritten by a variant).",
    )
    return parser


def prepare_price_lookup(frame: pd.DataFrame) -> dict[str, PriceLookup]:
    out: dict[str, PriceLookup] = {}
    for ticker, group in frame.groupby("ticker_normalized", sort=False):
        ordered = group.sort_values("date")
        out[ticker] = PriceLookup(
            dates=ordered["date"].to_numpy(dtype="datetime64[D]"),
            closes=ordered["close"].to_numpy(dtype=float),
        )
    return out


def first_on_or_after(lookup: PriceLookup, day: np.datetime64) -> Optional[int]:
    idx = int(np.searchsorted(lookup.dates, day, side="left"))
    if idx >= len(lookup.dates):
        return None
    return idx


def entry_index_for_filing(
    lookup: PriceLookup,
    filed_day: np.datetime64,
    entry_timing: str = "same_close",
) -> Optional[int]:
    """Entry session index for a filing under the chosen timing convention.

    ``same_close``: first session on/after filed_day (historical default).
    ``next_close``: first session STRICTLY after filed_day — conservative,
    since a filing published after hours is not tradable at that day's close.
    A weekend/holiday filing maps to the same next session under both rules.
    """
    side = "left" if entry_timing == "same_close" else "right"
    idx = int(np.searchsorted(lookup.dates, filed_day, side=side))
    if idx >= len(lookup.dates):
        return None
    return idx


def exact_date_index(lookup: PriceLookup, day: np.datetime64) -> Optional[int]:
    """Index of ``day`` only when an exact daily bar exists."""
    idx = int(np.searchsorted(lookup.dates, day, side="left"))
    if idx >= len(lookup.dates) or lookup.dates[idx] != day:
        return None
    return idx


def compute_return(closes: np.ndarray, start_idx: int, end_idx: int) -> Optional[float]:
    start = closes[start_idx]
    end = closes[end_idx]
    if pd.isna(start) or pd.isna(end) or start == 0:
        return None
    return float(end / start - 1.0)


def compute_momentum_features(
    *,
    ticker_lookup: PriceLookup,
    benchmark_lookup: Optional[PriceLookup],
    entry_idx: int,
    entry_day: np.datetime64,
) -> dict[str, Optional[float]]:
    out: dict[str, Optional[float]] = {}
    benchmark_entry_idx = first_on_or_after(benchmark_lookup, entry_day) if benchmark_lookup is not None else None
    for window in MOMENTUM_WINDOWS:
        stock_mom = compute_return(ticker_lookup.closes, entry_idx - window, entry_idx) if entry_idx >= window else None
        benchmark_mom = (
            compute_return(benchmark_lookup.closes, benchmark_entry_idx - window, benchmark_entry_idx)
            if benchmark_lookup is not None and benchmark_entry_idx is not None and benchmark_entry_idx >= window
            else None
        )
        out[f"excess_mom_{window}d"] = (
            stock_mom - benchmark_mom if stock_mom is not None and benchmark_mom is not None else None
        )

    if all(out[f"excess_mom_{window}d"] is not None for window in MOMENTUM_WINDOWS):
        out["momentum_score"] = sum(
            MOMENTUM_SCORE_WEIGHTS[window] * out[f"excess_mom_{window}d"]
            for window in MOMENTUM_WINDOWS
        )
    else:
        out["momentum_score"] = None
    return out


def benchmark_return(
    lookup: Optional[PriceLookup],
    entry_day: np.datetime64,
    exit_day: np.datetime64,
) -> tuple[Optional[str], Optional[str], Optional[float], Optional[float], Optional[float]]:
    if lookup is None:
        return None, None, None, None, None
    entry_idx = first_on_or_after(lookup, entry_day)
    if entry_idx is None:
        return None, None, None, None, None
    exit_idx = first_on_or_after(lookup, exit_day)
    if exit_idx is None:
        return str(lookup.dates[entry_idx]), None, float(lookup.closes[entry_idx]), None, None
    entry_close = float(lookup.closes[entry_idx])
    exit_close = float(lookup.closes[exit_idx])
    ret = compute_return(lookup.closes, entry_idx, exit_idx)
    return str(lookup.dates[entry_idx]), str(lookup.dates[exit_idx]), entry_close, exit_close, ret


def add_co_trade_counts(frame: pd.DataFrame, *, window_days: int = 5) -> pd.DataFrame:
    data = frame.copy()
    data["co_trade_count_5d_public_known"] = 0
    eligible = data.dropna(subset=["ticker_normalized", "traded_date", "name"])
    for _ticker, group in eligible.groupby("ticker_normalized", sort=False):
        dates = group["traded_date"].dt.normalize()
        filed_dates = group["filed_date"].dt.normalize()
        names = group["name"].fillna("")
        for idx, traded_date, filed_date, name in zip(group.index, dates, filed_dates, names):
            window_start = traded_date - pd.Timedelta(days=window_days)
            window_end = traded_date + pd.Timedelta(days=window_days)
            mask = (dates >= window_start) & (dates <= window_end) & (names != name)
            public_known_mask = mask & (filed_dates < filed_date)
            data.at[idx, "co_trade_count_5d_public_known"] = int(names[public_known_mask].nunique())
    return data


def add_prior_counts(frame: pd.DataFrame) -> pd.DataFrame:
    ordered = frame.sort_values(["filed_date", "source_purchase_id"]).copy()
    ordered["ticker_prior_trades"] = ordered.groupby("ticker_normalized").cumcount()
    ordered["name_prior_trades"] = ordered.groupby("name").cumcount()
    ordered["name_ticker_prior_trades"] = ordered.groupby(["name", "ticker_normalized"]).cumcount()

    # 365-day trailing same-ticker count: shared with the combined enrichment.
    ordered["ticker_prior_trades_1y"] = compute_ticker_prior_trades_1y(ordered)

    # Legacy aliases keep older notebooks/scripts readable while the active model uses "trades".
    ordered["ticker_prior_events"] = ordered["ticker_prior_trades"]
    ordered["name_prior_events"] = ordered["name_prior_trades"]
    ordered["name_ticker_prior_events"] = ordered["name_ticker_prior_trades"]
    ordered["ticker_prior_events_1y"] = ordered["ticker_prior_trades_1y"]
    return ordered.sort_values("source_purchase_id").reset_index(drop=True)


def add_politician_skill_scores(frame: pd.DataFrame) -> pd.DataFrame:
    # Historical table is a single source with a consistent name format, so it
    # groups on the raw name. The combined historical+live enrichment in
    # ml_core.datasets bridges the two name formats via politician_name_key.
    return compute_politician_history(frame, name_keys=frame["name"])


def main() -> None:
    args = build_parser().parse_args()

    output_table = args.output_table or OUTPUT_TABLE
    if args.entry_timing != "same_close" and output_table == OUTPUT_TABLE:
        raise SystemExit(
            "refusing to overwrite the headline table with an entry-timing "
            f"variant: pass --output-table (e.g. {OUTPUT_TABLE}_nextclose)"
        )

    conn = sqlite3.connect(args.db_path)

    purchases = pd.read_sql_query(
        f"""
        SELECT
            id AS source_purchase_id,
            ticker,
            ticker_normalized,
            ticker_type,
            company,
            traded_date,
            transaction_type,
            trade_size_usd,
            status,
            subholding,
            description,
            name,
            filed_date,
            party,
            district,
            chamber,
            comments,
            excess_return AS source_excess_return,
            state
        FROM {SOURCE_TABLE}
        ORDER BY id
        """,
        conn,
    )
    prices = pd.read_sql_query(
        f"""
        SELECT ticker_normalized, date, close
        FROM {PRICE_TABLE}
        WHERE close IS NOT NULL
        ORDER BY ticker_normalized, date
        """,
        conn,
    )

    if purchases.empty:
        raise SystemExit(f"{SOURCE_TABLE} is empty")

    purchases["traded_date"] = pd.to_datetime(purchases["traded_date"], errors="coerce")
    purchases["filed_date"] = pd.to_datetime(purchases["filed_date"], errors="coerce")
    # Keep every source purchase. Rows that cannot be priced must remain in the
    # event table with an explicit missing_reason instead of disappearing.
    purchases = purchases.copy()
    purchases["disclosure_delay_days"] = (
        purchases["filed_date"] - purchases["traded_date"]
    ).dt.days.astype("float")
    purchases = add_co_trade_counts(purchases)

    # Exact amounts are valid disclosed values, not missing ranges. Keep the
    # parser's legacy default for reproducibility tests, but canonical rebuilds
    # retain exact amounts.
    size_parts = purchases["trade_size_usd"].apply(
        lambda value: parse_trade_size(value, allow_single_exact=True)
    )
    purchases["trade_size_low_usd"] = size_parts.apply(lambda x: x[0])
    purchases["trade_size_high_usd"] = size_parts.apply(lambda x: x[1])
    purchases["trade_size_mid_usd"] = size_parts.apply(lambda x: x[2])
    purchases["label_source_excess"] = purchases["source_excess_return"].apply(
        lambda x: int(x > 0.0) if pd.notna(x) else None
    )

    prices["date"] = pd.to_datetime(prices["date"], errors="coerce")
    prices = prices.dropna(subset=["date", "close"]).copy()

    event_rows: list[dict] = []
    price_lookup = prepare_price_lookup(prices) if not prices.empty else {}
    benchmark_lookup = price_lookup.get(args.benchmark_ticker.upper())

    for row in purchases.itertuples(index=False):
        base = {
                    "source_purchase_id": int(row.source_purchase_id),
                    "ticker": row.ticker,
                    "ticker_normalized": row.ticker_normalized,
                    "ticker_type": row.ticker_type,
                    "company": row.company,
                    "name": row.name,
                    "party": row.party,
                    "district": row.district,
                    "chamber": row.chamber,
                    "state": row.state,
                    "trade_size_usd": row.trade_size_usd,
                    "trade_size_low_usd": row.trade_size_low_usd,
                    "trade_size_high_usd": row.trade_size_high_usd,
                    "trade_size_mid_usd": row.trade_size_mid_usd,
                    "subholding": row.subholding,
                    "description": row.description,
                    "comments": row.comments,
                    "traded_date": row.traded_date.date().isoformat() if pd.notna(row.traded_date) else None,
                    "filed_date": row.filed_date.date().isoformat() if pd.notna(row.filed_date) else None,
                    "disclosure_delay_days": row.disclosure_delay_days,
                    "co_trade_count_5d_public_known": row.co_trade_count_5d_public_known,
                    "excess_mom_5d": None,
                    "excess_mom_20d": None,
                    "excess_mom_60d": None,
                    "excess_mom_120d": None,
                    "momentum_score": None,
                    "entry_date": None,
                    "entry_close": None,
                    "exit_date": None,
                    "exit_close": None,
                    "forward_return_20d": None,
                    "pre_5d_return": None,
                    "pre_20d_return": None,
                    "benchmark_ticker": args.benchmark_ticker.upper(),
                    "benchmark_entry_date": None,
                    "benchmark_entry_close": None,
                    "benchmark_exit_date": None,
                    "benchmark_exit_close": None,
                    "benchmark_return_20d": None,
                    "benchmark_pre_5d_return": None,
                    "benchmark_pre_20d_return": None,
                    "excess_return_20d": None,
                    "label_return_20d": None,
                    "label_excess_20d": None,
                    "source_excess_return": row.source_excess_return,
                    "label_source_excess": row.label_source_excess,
                    "price_target_available": 0,
                    "missing_reason": None,
        }
        if pd.isna(row.filed_date):
            base["missing_reason"] = "missing_filed_date"
            event_rows.append(base)
            continue
        if not row.ticker_normalized:
            base["missing_reason"] = "missing_ticker"
            event_rows.append(base)
            continue
        if pd.notna(row.traded_date) and row.filed_date < row.traded_date:
            base["missing_reason"] = "negative_disclosure_delay"
            event_rows.append(base)
            continue
        if benchmark_lookup is None:
            base["missing_reason"] = "missing_benchmark_history"
            event_rows.append(base)
            continue

        filed_day = np.datetime64(row.filed_date.date(), "D")
        if filed_day < benchmark_lookup.dates[0]:
            base["missing_reason"] = "benchmark_history_starts_after_filing"
            event_rows.append(base)
            continue
        benchmark_entry_idx = entry_index_for_filing(
            benchmark_lookup, filed_day, args.entry_timing
        )
        if benchmark_entry_idx is None:
            base["missing_reason"] = "missing_benchmark_entry"
            event_rows.append(base)
            continue
        benchmark_exit_idx = benchmark_entry_idx + args.holding_days
        if benchmark_exit_idx >= len(benchmark_lookup.dates):
            base["missing_reason"] = "missing_benchmark_exit"
            event_rows.append(base)
            continue

        entry_day = benchmark_lookup.dates[benchmark_entry_idx]
        exit_day = benchmark_lookup.dates[benchmark_exit_idx]
        ticker_lookup = price_lookup.get(row.ticker_normalized)
        if ticker_lookup is None:
            base["missing_reason"] = "missing_price_history"
            event_rows.append(base)
            continue
        entry_idx = exact_date_index(ticker_lookup, entry_day)
        if entry_idx is None:
            base["missing_reason"] = "missing_exact_entry_session"
            event_rows.append(base)
            continue
        exit_idx = exact_date_index(ticker_lookup, exit_day)
        if exit_idx is None:
            base["missing_reason"] = "missing_exact_exit_session"
            event_rows.append(base)
            continue

        entry_close = float(ticker_lookup.closes[entry_idx])
        exit_close = float(ticker_lookup.closes[exit_idx])
        forward_return = compute_return(ticker_lookup.closes, entry_idx, exit_idx)

        pre_5d_return = compute_return(ticker_lookup.closes, entry_idx - 5, entry_idx) if entry_idx >= 5 else None
        pre_20d_return = compute_return(ticker_lookup.closes, entry_idx - 20, entry_idx) if entry_idx >= 20 else None

        benchmark_entry_date = str(benchmark_lookup.dates[benchmark_entry_idx])
        benchmark_exit_date = str(benchmark_lookup.dates[benchmark_exit_idx])
        benchmark_entry_close = float(benchmark_lookup.closes[benchmark_entry_idx])
        benchmark_exit_close = float(benchmark_lookup.closes[benchmark_exit_idx])
        benchmark_forward_return = compute_return(
            benchmark_lookup.closes, benchmark_entry_idx, benchmark_exit_idx
        )
        benchmark_pre_5d_return = (
            compute_return(benchmark_lookup.closes, benchmark_entry_idx - 5, benchmark_entry_idx)
            if benchmark_entry_idx >= 5 else None
        )
        benchmark_pre_20d_return = (
            compute_return(benchmark_lookup.closes, benchmark_entry_idx - 20, benchmark_entry_idx)
            if benchmark_entry_idx >= 20 else None
        )
        momentum_features = compute_momentum_features(
            ticker_lookup=ticker_lookup,
            benchmark_lookup=benchmark_lookup,
            entry_idx=entry_idx,
            entry_day=entry_day,
        )

        excess_return = (
            forward_return - benchmark_forward_return
            if forward_return is not None and benchmark_forward_return is not None
            else None
        )

        event_rows.append(
            {
                **base,
                **momentum_features,
                "entry_date": pd.Timestamp(entry_day).date().isoformat(),
                "entry_close": entry_close,
                "exit_date": pd.Timestamp(exit_day).date().isoformat(),
                "exit_close": exit_close,
                "forward_return_20d": forward_return,
                "pre_5d_return": pre_5d_return,
                "pre_20d_return": pre_20d_return,
                "benchmark_entry_date": benchmark_entry_date,
                "benchmark_entry_close": benchmark_entry_close,
                "benchmark_exit_date": benchmark_exit_date,
                "benchmark_exit_close": benchmark_exit_close,
                "benchmark_return_20d": benchmark_forward_return,
                "benchmark_pre_5d_return": benchmark_pre_5d_return,
                "benchmark_pre_20d_return": benchmark_pre_20d_return,
                "excess_return_20d": excess_return,
                "label_return_20d": int(forward_return is not None and forward_return > 0.0),
                "label_excess_20d": int(excess_return > 0.0) if excess_return is not None else None,
                "price_target_available": int(forward_return is not None and excess_return is not None),
            }
        )

    events = pd.DataFrame(event_rows)
    if events.empty:
        raise SystemExit("No event rows could be built from the current data")

    events = add_prior_counts(events)
    events = add_politician_skill_scores(events)
    events = events.sort_values("source_purchase_id").reset_index(drop=True)

    # Validate the complete labeled frame before replacing any destination
    # table. This catches date shifts, benchmark-window collapse, stale prices,
    # arithmetic errors, and label errors while the previous table is intact.
    from ml_core.event_integrity import assert_no_integrity_errors, audit_event_rows

    integrity_issues = audit_event_rows(
        events,
        prices,
        source="historical_builder",
        benchmark_ticker=args.benchmark_ticker,
        holding_days=args.holding_days,
        entry_timing=args.entry_timing,
    )
    assert_no_integrity_errors(integrity_issues, context=f"build {output_table}")

    events.to_sql(output_table, conn, if_exists="replace", index=False)

    conn.execute(f"CREATE INDEX IF NOT EXISTS idx_{output_table}_filed_date ON {output_table}(filed_date)")
    conn.execute(f"CREATE INDEX IF NOT EXISTS idx_{output_table}_ticker ON {output_table}(ticker_normalized)")
    conn.execute(f"CREATE INDEX IF NOT EXISTS idx_{output_table}_label_excess ON {output_table}(label_excess_20d)")
    conn.commit()

    if args.csv_out:
        out_path = Path(args.csv_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        events.to_csv(out_path, index=False)

    summary = {
        "rows": int(len(events)),
        "distinct_tickers": int(events["ticker_normalized"].nunique()),
        "distinct_names": int(events["name"].nunique()),
        "min_filed_date": str(events["filed_date"].min()),
        "max_filed_date": str(events["filed_date"].max()),
        "price_target_rows": int(events["price_target_available"].sum()),
        "label_excess_rows": int(events["label_excess_20d"].notna().sum()),
        "label_return_rows": int(events["label_return_20d"].notna().sum()),
        "label_source_excess_rows": int(events["label_source_excess"].notna().sum()),
    }
    print(summary)


if __name__ == "__main__":
    main()
