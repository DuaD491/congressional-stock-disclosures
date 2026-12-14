"""Shared column defaults applied to every train/validation/test frame.

Historical (Quiver-derived) and live-pipeline event rows do not expose exactly
the same columns; this module fills the gaps with explicit neutral defaults so
that every split sees the same schema. Previously this block was duplicated in
``train_baseline.prepare_feature_frame`` and
``compare_live_holdout.apply_training_buckets``.
"""
import numpy as np
import pandas as pd

from ml_core.feature_config import (
    COMMITTEE_CATEGORICAL_COLS,
    COMMITTEE_FEATURE_COLS,
    MOMENTUM_SCORE_COLS,
    MOMENTUM_SEPARATE_COLS,
    VIX_CATEGORICAL_COLS,
    VIX_NUMERIC_COLS,
)


# Renames from older event tables; the active code uses the "trades" names.
LEGACY_PRIOR_TRADE_COLS = {
    "ticker_prior_trades_1y": "ticker_prior_events_1y",
    "name_prior_trades": "name_prior_events",
    "name_ticker_prior_trades": "name_ticker_prior_events",
    "politician_prior_known_trades_disclosure": "politician_prior_known_count_disclosure",
    "politician_prior_known_trades_trade": "politician_prior_known_count_trade",
}


def ensure_feature_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Fill missing feature columns with neutral defaults, in place.

    Mutates and returns ``frame``. Callers should pass a copy if the input
    must stay untouched.
    """
    frame["filed_date"] = pd.to_datetime(frame["filed_date"])
    frame["filed_month"] = frame["filed_date"].dt.month.astype(str)
    frame["chamber"] = frame["chamber"].fillna("__MISSING__")
    delay = pd.to_numeric(frame["disclosure_delay_days"], errors="coerce")
    negative = delay < 0
    if negative.any():
        examples = frame.loc[negative, ["filed_date", "disclosure_delay_days"]].head(5)
        raise ValueError(
            "negative disclosure_delay_days found; source chronology must be "
            f"resolved instead of clipped: {examples.to_dict('records')}"
        )
    frame["disclosure_delay_days"] = delay
    for new_col, old_col in LEGACY_PRIOR_TRADE_COLS.items():
        if new_col not in frame.columns:
            frame[new_col] = frame[old_col] if old_col in frame.columns else 0
    for col in (
        "politician_prior_known_trades_disclosure",
        "politician_prior_known_trades_trade",
    ):
        if col not in frame.columns:
            frame[col] = 0
    for col in (
        "politician_skill_score_disclosure",
        "politician_skill_score_trade",
    ):
        if col not in frame.columns:
            frame[col] = 0.5
    if "co_trade_count_5d_public_known" not in frame.columns:
        frame["co_trade_count_5d_public_known"] = 0
    for col in COMMITTEE_FEATURE_COLS:
        if col not in frame.columns:
            frame[col] = 0
    for col in COMMITTEE_CATEGORICAL_COLS:
        if col not in frame.columns:
            frame[col] = "none"
        frame[col] = frame[col].fillna("none")
    for col in VIX_NUMERIC_COLS:
        if col not in frame.columns:
            frame[col] = np.nan
    for col in VIX_CATEGORICAL_COLS:
        if col not in frame.columns:
            frame[col] = "unknown"
        frame[col] = frame[col].fillna("unknown")
    for col in MOMENTUM_SEPARATE_COLS + MOMENTUM_SCORE_COLS:
        if col not in frame.columns:
            frame[col] = np.nan
    return frame


def apply_training_buckets(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
    *,
    top_tickers: int,
    top_names: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Copy the three split frames and fill shared feature-column defaults.

    ``top_tickers``/``top_names`` are kept for call-site compatibility: the
    raw ticker and politician-name one-hot buckets were removed from the
    default feature set, so the arguments are currently unused.
    """
    train = train.copy()
    val = val.copy()
    test = test.copy()
    for frame in (train, val, test):
        ensure_feature_columns(frame)
    return train, val, test


def add_derived_match_flags(frame: pd.DataFrame) -> pd.DataFrame:
    """Binary flags derived from the committee-sector match level."""
    out = frame.copy()
    level = out["committee_sector_match_level"].fillna("none").astype(str)
    out["committee_sector_match_level_none"] = level.eq("none").astype(float)
    out["committee_sector_match_level_partial"] = level.eq("partial").astype(float)
    return out
