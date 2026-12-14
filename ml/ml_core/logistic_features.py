"""Logistic-regression-specific feature engineering.

Input tables
------------
This module receives already-loaded event frames. The calling experiment must
name the historical/live tables used to build those frames.

The generic matrix is intentionally left unchanged. This candidate matrix makes
four model-appropriate changes for a regularized linear classifier:

1. ``log1p`` transforms right-skewed non-negative size/count features.
2. Near-duplicate numeric predictors are removed so L2 regularization does not
   split one signal across several almost-identical columns.
3. Filing month is represented by sine/cosine terms, preserving December-
   January adjacency with two columns instead of twelve unrelated dummies.
4. The remaining committee match category uses reference (drop-first) one-hot
   encoding, avoiding an exactly redundant dummy column.

All transformations are fixed from domain reasoning. Means, standard
deviations, and categorical levels come from the fit frame only.
"""

import numpy as np
import pandas as pd

from ml_core.design import _standardize
from ml_core.feature_config import (
    BASE_NUMERIC_COLS,
    DEFAULT_CATEGORICAL_COLS,
    MOMENTUM_SEPARATE_COLS,
)


LOGISTIC_LOG1P_COLS = (
    "trade_size_mid_usd",
    "disclosure_delay_days",
    "ticker_prior_trades_1y",
    "co_trade_count_5d_public_known",
    "politician_prior_known_trades_disclosure",
    "politician_prior_known_trades_trade",
    "active_committee_count_trade_date",
    "committee_sector_match_count",
)

# These columns have an almost-equivalent predictor already retained.
LOGISTIC_DROP_REDUNDANT_NUMERIC = (
    "politician_skill_score_trade",
    "politician_prior_known_trades_trade",
    "has_committee_sector_match",
    "pre_5d_return",
    "pre_20d_return",
)

LOGISTIC_CATEGORICAL_COLS = tuple(
    col for col in DEFAULT_CATEGORICAL_COLS if col != "filed_month"
)


def logistic_numeric_cols() -> list[str]:
    """Numeric columns in the tailored Logistic matrix."""
    cols = [*BASE_NUMERIC_COLS, *MOMENTUM_SEPARATE_COLS]
    cols = [col for col in cols if col not in LOGISTIC_DROP_REDUNDANT_NUMERIC]
    return [*cols, "filed_month_sin", "filed_month_cos"]


def apply_logistic_transforms(frame: pd.DataFrame) -> pd.DataFrame:
    """Apply fixed nonlinear transforms without estimating frame statistics."""
    out = frame.copy()

    month = pd.to_numeric(out["filed_month"], errors="coerce")
    invalid_month = month.isna() | ~month.between(1, 12)
    if invalid_month.any():
        raise ValueError(
            f"filed_month contains {int(invalid_month.sum())} invalid value(s); "
            "expected integers 1 through 12"
        )
    angle = 2.0 * np.pi * (month - 1.0) / 12.0
    out["filed_month_sin"] = np.sin(angle)
    out["filed_month_cos"] = np.cos(angle)

    for col in LOGISTIC_LOG1P_COLS:
        if col not in out.columns:
            continue
        values = pd.to_numeric(out[col], errors="coerce")
        negative = values.notna() & values.lt(0.0)
        if negative.any():
            raise ValueError(
                f"{col} contains {int(negative.sum())} negative value(s); "
                "tailored Logistic log1p features must be non-negative"
            )
        out[col] = np.log1p(values)
    return out


def _reference_one_hot(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
    columns: tuple[str, ...],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Drop-first one-hot encoding with levels learned from training only."""
    encoded: list[pd.DataFrame] = []
    for frame in (train, val, test):
        pieces: list[pd.DataFrame] = []
        for col in columns:
            train_values = train[col].fillna("__MISSING__").astype(str)
            known = sorted(train_values.unique().tolist())
            if not known:
                known = ["__MISSING__"]
            categories = [*known, "__UNSEEN__"]

            values = frame[col].fillna("__MISSING__").astype(str)
            values = values.where(values.isin(known), "__UNSEEN__")
            categorical = pd.Categorical(values, categories=categories)
            dummies = pd.get_dummies(
                categorical,
                prefix=col,
                dtype=float,
                drop_first=True,
            )
            dummies.index = frame.index
            pieces.append(dummies)
        encoded.append(
            pd.concat(pieces, axis=1)
            if pieces
            else pd.DataFrame(index=frame.index)
        )

    train_cat, val_cat, test_cat = encoded
    val_cat = val_cat.reindex(columns=train_cat.columns, fill_value=0.0)
    test_cat = test_cat.reindex(columns=train_cat.columns, fill_value=0.0)
    return train_cat, val_cat, test_cat


def build_logistic_design_matrices(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Build the tailored Logistic matrix using fit-frame statistics only."""
    numeric = logistic_numeric_cols()
    train_t, val_t, test_t = (
        apply_logistic_transforms(frame) for frame in (train, val, test)
    )

    train_num, val_num, test_num = _standardize(
        train_t[numeric].astype(float),
        val_t[numeric].astype(float),
        test_t[numeric].astype(float),
    )
    train_cat, val_cat, test_cat = _reference_one_hot(
        train_t,
        val_t,
        test_t,
        LOGISTIC_CATEGORICAL_COLS,
    )

    train_x = pd.concat([train_num, train_cat], axis=1)
    val_x = pd.concat([val_num, val_cat], axis=1)
    test_x = pd.concat([test_num, test_cat], axis=1)
    return (
        train_x.to_numpy(dtype=float),
        val_x.to_numpy(dtype=float),
        test_x.to_numpy(dtype=float),
        train_x.columns.tolist(),
    )
