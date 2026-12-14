"""Opt-in active-feature corrections for validation-only comparison.

These corrections alter features, never labels or returns:

``exact_trade_size``
    Retain a historical single exact disclosed amount when the legacy midpoint
    is missing.

``sector_unknown``
    Encode missing Yahoo sector metadata as an explicit ``unknown`` committee
    match level instead of incorrectly treating it as a known no-match.

The combined variant applies both. Nothing here changes canonical event tables;
candidate selection must happen on earlier validation folds.
"""
from __future__ import annotations

import pandas as pd

from ml_core.trade_size import parse_trade_size


ACTIVE_FEATURE_CORRECTION_VARIANTS = (
    "control",
    "exact_trade_size",
    "sector_unknown",
    "exact_trade_size_sector_unknown",
)


def apply_active_feature_corrections(
    frame: pd.DataFrame,
    *,
    variant: str,
) -> pd.DataFrame:
    """Return ``frame`` with the requested feature-only correction."""
    if variant not in ACTIVE_FEATURE_CORRECTION_VARIANTS:
        raise ValueError(f"unknown active-feature correction variant: {variant!r}")
    data = frame.copy()

    if variant in {"exact_trade_size", "exact_trade_size_sector_unknown"}:
        if "trade_size_usd" not in data or "trade_size_mid_usd" not in data:
            raise KeyError("exact trade-size correction requires trade_size_usd and trade_size_mid_usd")
        source = data.get("row_source", pd.Series("", index=data.index)).astype(str)
        exact_mid = data["trade_size_usd"].map(
            lambda value: parse_trade_size(value, allow_single_exact=True)[2]
        )
        fill = (
            source.eq("historical")
            & pd.to_numeric(data["trade_size_mid_usd"], errors="coerce").isna()
            & exact_mid.notna()
        )
        data.loc[fill, "trade_size_mid_usd"] = exact_mid.loc[fill]

    if variant in {"sector_unknown", "exact_trade_size_sector_unknown"}:
        required = {"security_yahoo_sector", "committee_sector_match_level"}
        missing = required - set(data.columns)
        if missing:
            raise KeyError(f"sector-unknown correction missing columns: {sorted(missing)}")
        sector = data["security_yahoo_sector"].fillna("").astype(str).str.strip()
        unknown = sector.eq("")
        data.loc[unknown, "committee_sector_match_level"] = "unknown"

    return data


def correction_counts(before: pd.DataFrame, after: pd.DataFrame) -> dict[str, int]:
    """Count rows changed by each active-feature correction."""
    if len(before) != len(after):
        raise ValueError("feature correction must preserve row count")
    old_mid = pd.to_numeric(before["trade_size_mid_usd"], errors="coerce")
    new_mid = pd.to_numeric(after["trade_size_mid_usd"], errors="coerce")
    old_level = before["committee_sector_match_level"].astype(str)
    new_level = after["committee_sector_match_level"].astype(str)
    return {
        "rows": int(len(before)),
        "trade_size_mid_rows_changed": int(
            ((old_mid.isna() != new_mid.isna()) | (old_mid.fillna(0) != new_mid.fillna(0))).sum()
        ),
        "committee_match_level_rows_changed": int((old_level != new_level).sum()),
    }
