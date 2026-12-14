"""Point-in-time liquidity features from the project's own daily price tables.

For each event, ADV20 is the mean of close * volume over the 20 completed stock
sessions strictly before ``entry_date``. Excluding the entry session avoids
assuming its closing volume was known when the disclosure became tradable.
Historical rows key on normalized ticker; live rows key on security_id.
"""

from __future__ import annotations

import sqlite3

import numpy as np
import pandas as pd

from ml_core.design import _standardize
from ml_core.gnb_features import build_gnb_design_matrices


ADV20_COL = "adv20_dollar_volume_usd"
LOG_ADV20_COL = "log1p_adv20_dollar_volume"
SIZE_TO_ADV20_COL = "trade_size_to_adv20"
LIQUIDITY_FEATURE_COLS = (LOG_ADV20_COL, SIZE_TO_ADV20_COL)
LOOKBACK_SESSIONS = 20


def load_liquidity_prices(
    db_path: str,
    *,
    historical_tickers: list[str],
    live_security_ids: list[int],
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
) -> pd.DataFrame:
    """Load close and volume under the same source keys used by event rows."""
    conn = sqlite3.connect(db_path)
    frames: list[pd.DataFrame] = []
    if historical_tickers:
        placeholders = ",".join("?" for _ in historical_tickers)
        frames.append(
            pd.read_sql_query(
                f"""
                SELECT 'historical' AS price_source,
                       ticker_normalized,
                       NULL AS security_id,
                       date,
                       close,
                       volume
                FROM ml_baseline_prices_daily
                WHERE ticker_normalized IN ({placeholders})
                  AND date >= ? AND date < ?
                """,
                conn,
                params=[
                    *historical_tickers,
                    pd.Timestamp(start_date).strftime("%Y-%m-%d"),
                    pd.Timestamp(end_date).strftime("%Y-%m-%d"),
                ],
            )
        )
    if live_security_ids:
        placeholders = ",".join("?" for _ in live_security_ids)
        frames.append(
            pd.read_sql_query(
                f"""
                SELECT 'live_pipeline' AS price_source,
                       s.ticker_primary AS ticker_normalized,
                       pd.security_id,
                       pd.date,
                       pd.close,
                       pd.volume
                FROM prices_daily pd
                JOIN securities s ON s.id = pd.security_id
                WHERE pd.security_id IN ({placeholders})
                  AND pd.date >= ? AND pd.date < ?
                """,
                conn,
                params=[
                    *live_security_ids,
                    pd.Timestamp(start_date).strftime("%Y-%m-%d"),
                    pd.Timestamp(end_date).strftime("%Y-%m-%d"),
                ],
            )
        )
    conn.close()
    if not frames:
        return pd.DataFrame(
            columns=[
                "price_source",
                "ticker_normalized",
                "security_id",
                "date",
                "close",
                "volume",
            ]
        )
    prices = pd.concat(frames, ignore_index=True, sort=False)
    prices["date"] = pd.to_datetime(prices["date"], errors="coerce")
    return prices.dropna(subset=["date"]).reset_index(drop=True)


def _event_key(row: pd.Series) -> tuple[str, object] | None:
    if row.get("row_source") == "live_pipeline":
        security_id = pd.to_numeric(row.get("security_id"), errors="coerce")
        return (
            ("live_pipeline", int(security_id))
            if pd.notna(security_id)
            else None
        )
    ticker = row.get("ticker_normalized")
    return ("historical", str(ticker)) if pd.notna(ticker) and str(ticker) else None


def _price_key(row: pd.Series) -> tuple[str, object] | None:
    if row.get("price_source") == "live_pipeline":
        security_id = pd.to_numeric(row.get("security_id"), errors="coerce")
        return (
            ("live_pipeline", int(security_id))
            if pd.notna(security_id)
            else None
        )
    ticker = row.get("ticker_normalized")
    return ("historical", str(ticker)) if pd.notna(ticker) and str(ticker) else None


def attach_liquidity_features(
    events: pd.DataFrame,
    prices: pd.DataFrame,
) -> pd.DataFrame:
    """Attach strict-before-entry ADV20 and trade-size/liquidity ratio."""
    result = events.copy()
    result["liquidity_price_date"] = pd.NaT
    result["liquidity_observations_20d"] = np.nan
    result[ADV20_COL] = np.nan
    result[LOG_ADV20_COL] = np.nan
    result[SIZE_TO_ADV20_COL] = np.nan
    if result.empty or prices.empty:
        return result

    prepared = prices.copy()
    prepared["date"] = pd.to_datetime(prepared["date"], errors="coerce")
    close = pd.to_numeric(prepared["close"], errors="coerce")
    volume = pd.to_numeric(prepared["volume"], errors="coerce")
    prepared["dollar_volume"] = (close * volume).where(
        close.gt(0.0) & volume.gt(0.0)
    )
    prepared["_key"] = prepared.apply(_price_key, axis=1)
    prepared = prepared.dropna(subset=["date", "_key"]).sort_values(
        ["price_source", "date"]
    )
    result["_key"] = result.apply(_event_key, axis=1)
    result["_cutoff"] = pd.to_datetime(result["entry_date"], errors="coerce")

    for key, event_group in result.dropna(subset=["_key", "_cutoff"]).groupby(
        "_key", sort=False
    ):
        price_group = prepared[prepared["_key"] == key].sort_values("date").copy()
        if price_group.empty:
            continue
        price_group["liquidity_observations_20d"] = (
            price_group["dollar_volume"]
            .rolling(LOOKBACK_SESSIONS, min_periods=1)
            .count()
        )
        price_group[ADV20_COL] = price_group["dollar_volume"].rolling(
            LOOKBACK_SESSIONS, min_periods=LOOKBACK_SESSIONS
        ).mean()
        left = (
            event_group[["_cutoff"]]
            .assign(_event_index=event_group.index)
            .sort_values("_cutoff")
        )
        right = price_group[
            ["date", "liquidity_observations_20d", ADV20_COL]
        ].sort_values("date")
        matched = pd.merge_asof(
            left,
            right,
            left_on="_cutoff",
            right_on="date",
            direction="backward",
            allow_exact_matches=False,
        )
        indexes = matched["_event_index"].to_numpy()
        result.loc[indexes, "liquidity_price_date"] = matched["date"].to_numpy()
        result.loc[indexes, "liquidity_observations_20d"] = matched[
            "liquidity_observations_20d"
        ].to_numpy()
        result.loc[indexes, ADV20_COL] = matched[ADV20_COL].to_numpy()

    adv = pd.to_numeric(result[ADV20_COL], errors="coerce")
    trade_size = pd.to_numeric(result["trade_size_mid_usd"], errors="coerce")
    valid = adv.gt(0.0)
    result.loc[valid, LOG_ADV20_COL] = np.log1p(adv[valid])
    result.loc[valid, SIZE_TO_ADV20_COL] = trade_size[valid] / adv[valid]
    return result.drop(columns=["_key", "_cutoff"])


def enrich_liquidity_features(events: pd.DataFrame, *, db_path: str) -> pd.DataFrame:
    """Load the needed source-specific history and enrich all event rows."""
    if events.empty:
        return attach_liquidity_features(events, pd.DataFrame())
    cutoff = pd.to_datetime(events["entry_date"], errors="coerce")
    if cutoff.notna().sum() == 0:
        return attach_liquidity_features(events, pd.DataFrame())
    historical_tickers = sorted(
        events.loc[
            events["row_source"].ne("live_pipeline"), "ticker_normalized"
        ]
        .dropna()
        .astype(str)
        .unique()
        .tolist()
    )
    live_security_ids = (
        pd.to_numeric(
            events.loc[
                events["row_source"].eq("live_pipeline"), "security_id"
            ],
            errors="coerce",
        )
        .dropna()
        .astype(int)
        .unique()
        .tolist()
        if "security_id" in events.columns
        else []
    )
    prices = load_liquidity_prices(
        db_path,
        historical_tickers=historical_tickers,
        live_security_ids=live_security_ids,
        start_date=cutoff.min() - pd.Timedelta(days=60),
        end_date=cutoff.max() + pd.Timedelta(days=1),
    )
    return attach_liquidity_features(events, prices)


def build_liquidity_gnb_design_matrices(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    *,
    include_liquidity: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Plain log1p GNB matrix, optionally extended by the fixed liquidity block."""
    train_x, validation_x, test_x, names = build_gnb_design_matrices(
        train, validation, test, variant="log1p"
    )
    if not include_liquidity:
        return train_x, validation_x, test_x, names
    train_liq, validation_liq, test_liq = _standardize(
        train[list(LIQUIDITY_FEATURE_COLS)].astype(float),
        validation[list(LIQUIDITY_FEATURE_COLS)].astype(float),
        test[list(LIQUIDITY_FEATURE_COLS)].astype(float),
    )
    return (
        np.hstack([train_x, train_liq.to_numpy(dtype=float)]),
        np.hstack([validation_x, validation_liq.to_numpy(dtype=float)]),
        np.hstack([test_x, test_liq.to_numpy(dtype=float)]),
        [*names, *LIQUIDITY_FEATURE_COLS],
    )
