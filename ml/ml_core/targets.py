"""Leakage-safe target construction for return-ranking experiments."""

from __future__ import annotations

import numpy as np
import pandas as pd


EXCESS_RETURN_COL = "excess_return_20d"
TAIL_LABEL_COL = "label_excess_tail"


def fit_tail_threshold(
    train: pd.DataFrame,
    *,
    quantile: float,
    return_col: str = EXCESS_RETURN_COL,
) -> float:
    """Fit an excess-return tail cutoff from training rows only."""
    if not 0.0 < quantile < 1.0:
        raise ValueError("tail quantile must be strictly between 0 and 1")
    if return_col not in train.columns:
        raise ValueError(f"missing tail return column: {return_col}")
    values = pd.to_numeric(train[return_col], errors="coerce").to_numpy(dtype=float)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        raise ValueError("training data contains no finite excess returns")
    return float(np.quantile(finite, quantile))


def attach_tail_label(
    frame: pd.DataFrame,
    *,
    threshold: float,
    return_col: str = EXCESS_RETURN_COL,
    label_col: str = TAIL_LABEL_COL,
) -> pd.DataFrame:
    """Label rows using a previously fitted, fixed excess-return threshold."""
    if not np.isfinite(threshold):
        raise ValueError("tail threshold must be finite")
    if return_col not in frame.columns:
        raise ValueError(f"missing tail return column: {return_col}")
    result = frame.copy()
    values = pd.to_numeric(result[return_col], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("tail labeling requires finite excess returns")
    result[label_col] = (values >= threshold).astype(int)
    return result


def build_tail_labeled_splits(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    *,
    quantile: float,
    return_col: str = EXCESS_RETURN_COL,
    label_col: str = TAIL_LABEL_COL,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, float]:
    """Fit the cutoff on train, then apply it unchanged to every split."""
    threshold = fit_tail_threshold(train, quantile=quantile, return_col=return_col)
    return (
        attach_tail_label(
            train, threshold=threshold, return_col=return_col, label_col=label_col
        ),
        attach_tail_label(
            validation,
            threshold=threshold,
            return_col=return_col,
            label_col=label_col,
        ),
        attach_tail_label(
            test, threshold=threshold, return_col=return_col, label_col=label_col
        ),
        threshold,
    )
