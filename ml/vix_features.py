import re
import sqlite3
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd


VIX_TABLE = "market_vix_daily"
VIX_NUMERIC_COLS = [
    "vix_trade_level",
    "vix_trade_pre_5d_change",
    "vix_trade_pre_20d_change",
    "vix_disclosure_level",
]
VIX_CATEGORICAL_COLS: list[str] = []
VIX_ALL_NUMERIC_COLS = [
    *VIX_NUMERIC_COLS,
    "vix_disclosure_pre_5d_change",
    "vix_disclosure_pre_20d_change",
]
VIX_ALL_CATEGORICAL_COLS = [
    "vix_trade_regime",
    "vix_disclosure_regime",
]


@dataclass(frozen=True)
class VixSeries:
    dates: np.ndarray
    closes: np.ndarray


def initialize_vix_table(conn: sqlite3.Connection) -> None:
    conn.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {VIX_TABLE} (
            symbol TEXT NOT NULL,
            date TEXT NOT NULL,
            open REAL,
            high REAL,
            low REAL,
            close REAL,
            volume INTEGER,
            source TEXT NOT NULL,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY (symbol, date)
        );
        """
    )
    conn.execute(f"CREATE INDEX IF NOT EXISTS idx_{VIX_TABLE}_date ON {VIX_TABLE}(date);")
    conn.commit()


def load_vix_series(conn: sqlite3.Connection, vix_table: str = VIX_TABLE) -> Optional[VixSeries]:
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", vix_table):
        raise ValueError(f"invalid VIX table identifier: {vix_table!r}")
    if vix_table == VIX_TABLE:
        initialize_vix_table(conn)
    rows = conn.execute(
        f"""
        SELECT date, close
        FROM {vix_table}
        WHERE symbol = 'VIX'
          AND close IS NOT NULL
        ORDER BY date;
        """
    ).fetchall()
    if not rows:
        return None
    frame = pd.DataFrame(rows, columns=["date", "close"])
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    frame = frame.dropna(subset=["date", "close"]).sort_values("date")
    if frame.empty:
        return None
    return VixSeries(
        dates=frame["date"].to_numpy(dtype="datetime64[D]"),
        closes=frame["close"].to_numpy(dtype=float),
    )


def upsert_vix_rows(conn: sqlite3.Connection, rows: list[dict[str, object]]) -> int:
    initialize_vix_table(conn)
    if not rows:
        return 0
    conn.executemany(
        f"""
        INSERT INTO {VIX_TABLE} (symbol, date, open, high, low, close, volume, source)
        VALUES ('VIX', :date, :open, :high, :low, :close, :volume, :source)
        ON CONFLICT(symbol, date) DO UPDATE SET
            open=excluded.open,
            high=excluded.high,
            low=excluded.low,
            close=excluded.close,
            volume=excluded.volume,
            source=excluded.source,
            updated_at=CURRENT_TIMESTAMP;
        """,
        rows,
    )
    conn.commit()
    return len(rows)


def _idx_on_or_before(series: VixSeries, day: object) -> Optional[int]:
    if day is None or pd.isna(day):
        return None
    timestamp = pd.to_datetime(day, errors="coerce")
    if pd.isna(timestamp):
        return None
    date_value = np.datetime64(timestamp.date(), "D")
    idx = int(np.searchsorted(series.dates, date_value, side="right")) - 1
    return idx if idx >= 0 else None


def _change(series: VixSeries, idx: Optional[int], window: int) -> Optional[float]:
    if idx is None or idx < window:
        return None
    start = series.closes[idx - window]
    end = series.closes[idx]
    if pd.isna(start) or pd.isna(end) or start == 0:
        return None
    return float(end / start - 1.0)


def _level(series: VixSeries, idx: Optional[int]) -> Optional[float]:
    if idx is None:
        return None
    value = series.closes[idx]
    return None if pd.isna(value) else float(value)


def vix_regime(level: Optional[float]) -> str:
    if level is None or pd.isna(level):
        return "unknown"
    if level < 15.0:
        return "low"
    if level < 25.0:
        return "normal"
    return "high"


def enrich_vix_features(
    frame: pd.DataFrame, *, db_path: str = "data/ptr.db", vix_table: str = VIX_TABLE
) -> pd.DataFrame:
    """Attach VIX features from ``vix_table``.

    Shared dataset loaders pass ``ml_core.data_canon.CANONICAL_VIX_TABLE``.
    The low-level default remains the legacy table for backwards compatibility.
    """
    data = frame.copy()
    for col in VIX_ALL_NUMERIC_COLS:
        if col not in data.columns:
            data[col] = np.nan
    for col in VIX_ALL_CATEGORICAL_COLS:
        if col not in data.columns:
            data[col] = "unknown"
    if data.empty:
        return data

    conn = sqlite3.connect(db_path)
    series = load_vix_series(conn, vix_table)
    conn.close()
    if series is None:
        return data

    for idx, row in data.iterrows():
        trade_idx = _idx_on_or_before(series, row.get("traded_date"))
        disclosure_idx = _idx_on_or_before(series, row.get("filed_date"))

        trade_level = _level(series, trade_idx)
        disclosure_level = _level(series, disclosure_idx)

        data.at[idx, "vix_trade_level"] = trade_level
        data.at[idx, "vix_trade_pre_5d_change"] = _change(series, trade_idx, 5)
        data.at[idx, "vix_trade_pre_20d_change"] = _change(series, trade_idx, 20)
        data.at[idx, "vix_trade_regime"] = vix_regime(trade_level)

        data.at[idx, "vix_disclosure_level"] = disclosure_level
        data.at[idx, "vix_disclosure_pre_5d_change"] = _change(series, disclosure_idx, 5)
        data.at[idx, "vix_disclosure_pre_20d_change"] = _change(series, disclosure_idx, 20)
        data.at[idx, "vix_disclosure_regime"] = vix_regime(disclosure_level)

    return data
