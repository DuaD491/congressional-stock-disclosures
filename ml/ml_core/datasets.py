"""Event-table loading and walk-forward splits.

Canonical data sources:

- ``ml_baseline_events_spycandidate`` -- historical events built from the third-party
  Quiver-derived purchase dump (``ml/build_baseline_events.py``); used through
  2023.
- ``ml_live_events_spyclean`` -- events built by the project's own ingestion pipeline
  (``congress_ptr/trade_price_events.py``); used from 2024 onward.

The raw live event view exposes the politician skill/count features as
neutral constants and counts ``ticker_prior_trades_1y`` only within the live
table. ``load_combined_events`` repairs both centrally: it recomputes these
five history features point-in-time over the combined historical+live frame
(``ml_core.point_in_time.enrich_combined_history``), so callers see continuous,
cross-boundary values.
"""
import argparse
import sqlite3

import pandas as pd

from ml_core.active_feature_corrections import apply_active_feature_corrections
from ml_core.data_canon import (
    CANONICAL_ACTIVE_FEATURE_VARIANT,
    CANONICAL_VIX_TABLE,
)
from ml_core.event_frame import apply_training_buckets

HISTORICAL_END = pd.Timestamp("2023-12-31")
LIVE_START = pd.Timestamp("2024-01-01")


def read_labeled_events(conn: sqlite3.Connection, table: str, source: str) -> pd.DataFrame:
    """Rows with a usable SPY-excess label, tagged with their source."""
    frame = pd.read_sql_query(f"SELECT * FROM {table}", conn)
    if frame.empty:
        raise SystemExit(f"{table} is empty")
    frame = frame.dropna(subset=["filed_date", "label_excess_20d", "excess_return_20d"]).copy()
    if frame.empty:
        raise SystemExit(f"{table} has no labeled SPY-excess rows")
    frame["filed_date"] = pd.to_datetime(frame["filed_date"])
    frame["year"] = frame["filed_date"].dt.year
    frame["row_source"] = source
    return frame


def read_disclosure_universe(conn: sqlite3.Connection, table: str, source: str) -> pd.DataFrame:
    """All event-table rows (ticker + filing date), NOT label-filtered.

    Used as the counting universe for ``ticker_prior_trades_1y`` so a prior
    purchase in the event table counts even if its 20-session outcome was never
    computed. This is event-table semantics: rows present in
    the historical and live event tables regardless of label, but not raw
    disclosures that never entered the event tables.
    """
    frame = pd.read_sql_query(f"SELECT filed_date, ticker_normalized FROM {table}", conn)
    frame["filed_date"] = pd.to_datetime(frame["filed_date"], errors="coerce")
    frame = frame.dropna(subset=["filed_date", "ticker_normalized"]).copy()
    frame = frame[frame["ticker_normalized"].astype(str).str.strip() != ""]
    frame["row_source"] = source
    return frame


def read_cotrade_universe(conn: sqlite3.Connection, table: str) -> pd.DataFrame:
    """All event-table rows (labeled or not) with the columns co-trade needs."""
    frame = pd.read_sql_query(
        f"SELECT ticker_normalized, traded_date, filed_date, name FROM {table}", conn
    )
    frame["filed_date"] = pd.to_datetime(frame["filed_date"], errors="coerce")
    return frame


def build_cotrade_universe(historical_all: pd.DataFrame, live_all: pd.DataFrame) -> pd.DataFrame:
    """Cross-chamber, cross-source disclosure pool for co-trade counting.

    Every event-table row from BOTH tables, sliced to the same source boundaries
    the combined frame uses (historical filings on/before 2023, live filings from
    2024), so the co-trade count never resets at the House/Senate or 2023/2024
    boundary. Both tables already contain House and Senate rows.
    """
    cols = ["ticker_normalized", "traded_date", "filed_date", "name"]

    def _slice(frame: pd.DataFrame, keep: str) -> pd.DataFrame:
        filed = pd.to_datetime(frame["filed_date"], errors="coerce")
        mask = filed <= HISTORICAL_END if keep == "historical" else filed >= LIVE_START
        return frame.loc[mask, cols]

    return pd.concat(
        [_slice(historical_all, "historical"), _slice(live_all, "live")],
        ignore_index=True,
    )


def load_combined_events(args: argparse.Namespace) -> pd.DataFrame:
    """Historical rows through 2023 plus live-pipeline rows from 2024 onward.

    History features (``ticker_prior_trades_1y`` and the four politician
    features) are recomputed point-in-time over the full chronological frame
    via ``enrich_combined_history`` so live rows see prior historical trades
    and no longer carry the live view's placeholder values. Committee-sector
    and VIX features are then attached.
    """
    from committee_sector_features import enrich_committee_sector_features
    from ml_core.point_in_time import enrich_combined_history
    from vix_features import enrich_vix_features

    conn = sqlite3.connect(args.db_path)
    historical = read_labeled_events(conn, args.historical_table, "historical")
    live = read_labeled_events(conn, args.live_table, "live_pipeline")
    hist_universe = read_disclosure_universe(conn, args.historical_table, "historical")
    live_universe = read_disclosure_universe(conn, args.live_table, "live_pipeline")
    hist_all = read_cotrade_universe(conn, args.historical_table)
    live_all = read_cotrade_universe(conn, args.live_table)
    conn.close()

    cotrade_universe = build_cotrade_universe(hist_all, live_all)

    historical = historical[historical["filed_date"] <= HISTORICAL_END].copy()
    live = live[live["filed_date"] >= LIVE_START].copy()
    combined = pd.concat([historical, live], ignore_index=True, sort=False)
    combined = combined.sort_values(["filed_date", "row_source", "source_purchase_id"]).reset_index(drop=True)

    # Ticker prior-trade counts use all event-table rows within the same source
    # boundaries (labeled or not); the scored rows stay label-filtered. On the
    # current data the historical event rows <= 2023 are all labeled, so the
    # only rows this adds over the labeled set are unlabeled live rows.
    hist_universe = hist_universe[hist_universe["filed_date"] <= HISTORICAL_END]
    live_universe = live_universe[live_universe["filed_date"] >= LIVE_START]
    ticker_universe = pd.concat([hist_universe, live_universe], ignore_index=True, sort=False)

    combined = enrich_combined_history(
        combined, ticker_universe=ticker_universe, cotrade_universe=cotrade_universe
    )
    combined = enrich_committee_sector_features(combined, db_path=args.db_path)
    combined = apply_active_feature_corrections(
        combined,
        variant=getattr(
            args, "active_feature_variant", CANONICAL_ACTIVE_FEATURE_VARIANT
        ),
    )
    combined = enrich_vix_features(
        combined,
        db_path=args.db_path,
        vix_table=getattr(args, "vix_table", CANONICAL_VIX_TABLE),
    )
    return combined


def split_year(events: pd.DataFrame, test_year: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Yearly walk-forward split: train through Y-2, validate Y-1, test Y.

    Returns three empty frames when any split would be empty.
    """
    train = events[events["year"] <= test_year - 2].copy()
    validation = events[events["year"] == test_year - 1].copy()
    test = events[events["year"] == test_year].copy()
    if train.empty or validation.empty or test.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    return train, validation, test


def split_year_with_buckets(
    events: pd.DataFrame,
    test_year: int,
    *,
    top_tickers: int,
    top_names: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame] | None:
    """Walk-forward split plus shared feature-column defaults and the derived
    committee-match flags used by the focused Shallow-MLP scripts. Returns
    ``None`` when any split would be empty."""
    from ml_core.event_frame import add_derived_match_flags

    train, validation, test = split_year(events, test_year)
    if train.empty or validation.empty or test.empty:
        return None
    train, validation, test = apply_training_buckets(
        train,
        validation,
        test,
        top_tickers=top_tickers,
        top_names=top_names,
    )
    return (
        add_derived_match_flags(train),
        add_derived_match_flags(validation),
        add_derived_match_flags(test),
    )
