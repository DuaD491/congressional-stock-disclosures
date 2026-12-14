"""Tree-appropriate ("tweaked") design frames for gradient-boosted models.

Why this module is different from the GNB / MLP feature engineering
-------------------------------------------------------------------
``xgboost`` and ``HistGradientBoostingClassifier`` split on per-feature
thresholds and (with the ``hist`` binning both use here) bucket each feature
into quantiles. Any monotone per-feature transform -- z-score standardization,
per-feature multiplicative scaling, or ``log1p`` -- maps a split at ``t`` to a
split at ``f(t)`` and preserves quantile order exactly. It therefore leaves the
tree structure, the sample partition, and the predictions unchanged. Verified
empirically: a ``log1p`` vs raw HistGB fit is bit-identical.

So the MLP's per-feature scaling and the GNB's ``log1p`` are *inert* for these
models and are NOT usable "tweaks". The changes that actually move a tree are
the ones that change the information content:

1. Native categorical handling instead of one-hot: ``filed_month`` and
   ``committee_sector_match_level`` are passed as pandas ``category`` dtype so
   the models split on category subsets directly (HistGB
   ``categorical_features="from_dtype"``, XGBoost ``enable_categorical=True``).
2. Zero-inflation indicators: the zero-inflated count features get an explicit
   ``<col>_nonzero`` flag so the spike at zero is separable from the magnitude.
3. Dropping the near-duplicate numeric features (``|r|`` ~0.88-0.998) that only
   add split-competition noise.

No standardization and no ``log1p`` are applied here: both are inert for trees,
and skipping them keeps the tweaked frame's provenance obvious. The generic
one-hot matrix (``ml_core.gnb_features.build_gnb_design_matrices`` with the
``baseline`` and ``log1p`` variants) supplies the two control arms; this module
supplies only the tweaked arm.
"""
import numpy as np
import pandas as pd

from ml_core.feature_config import BASE_NUMERIC_COLS, MOMENTUM_SEPARATE_COLS
from ml_core.gnb_features import (
    GNB_DROP_REDUNDANT_NUMERIC,
    GNB_ZERO_INFLATED_COUNT_COLS,
)

# Native-categorical columns for the tree tweaked arm. Unlike the GNB
# "decorrelated" variant we KEEP ``committee_sector_match_level`` because native
# categorical encoding is not the collinear one-hot expansion the GNB drop was
# guarding against.
TREE_CATEGORICAL_COLS = ("filed_month", "committee_sector_match_level")


def _tweaked_numeric_cols() -> list[str]:
    """Base numeric + separate momentum, minus the near-duplicate numerics."""
    numeric = [*BASE_NUMERIC_COLS, *MOMENTUM_SEPARATE_COLS]
    return [c for c in numeric if c not in GNB_DROP_REDUNDANT_NUMERIC]


def _zero_flag(values: pd.Series) -> np.ndarray:
    """1.0 where value > 0, 0.0 where value == 0, NaN preserved (trees split on
    NaN natively). Negative values indicate a feature-contract error."""
    v = pd.to_numeric(values, errors="coerce")
    negative = v.notna() & v.lt(0.0)
    if negative.any():
        raise ValueError(
            f"zero-inflation source has {int(negative.sum())} negative value(s); "
            "count features must be non-negative"
        )
    flag = np.where(v.isna(), np.nan, (v.to_numpy() > 0.0).astype(float))
    return flag


def build_tree_tweaked_frames(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str], list[str]]:
    """Tree-appropriate tweaked frames for the three walk-forward splits.

    Numeric features are kept on their natural scale (no standardization/log1p,
    both inert for trees). Zero-inflation flags are appended, and the two
    categorical columns are cast to ``category`` dtype whose categories are
    fixed from the TRAIN split, so unseen validation/test categories become NaN
    (handled natively) and no test information leaks into the encoding.

    Returns ``(train_x, val_x, test_x, feature_names, categorical_cols)`` as
    pandas frames (native categoricals require DataFrame input for both models).
    """
    numeric = _tweaked_numeric_cols()
    categorical = [c for c in TREE_CATEGORICAL_COLS if c in train.columns]

    missing = [c for c in numeric if c not in train.columns]
    if missing:
        raise ValueError(f"tweaked tree frame missing numeric columns: {missing}")

    frames: list[pd.DataFrame] = []
    for split in (train, val, test):
        out = pd.DataFrame(index=split.index)
        for col in numeric:
            out[col] = pd.to_numeric(split[col], errors="coerce").astype(float)
        # Zero-inflation indicators for the zero-inflated count sources.
        for col in GNB_ZERO_INFLATED_COUNT_COLS:
            if col in numeric:
                out[f"{col}_nonzero"] = _zero_flag(split[col])
        for col in categorical:
            out[col] = split[col]
        frames.append(out)

    train_x, val_x, test_x = frames

    # Fix categories from TRAIN only; align val/test to them (unseen -> NaN).
    for col in categorical:
        categories = pd.Index(pd.unique(train_x[col].dropna()))
        dtype = pd.CategoricalDtype(categories=categories)
        train_x[col] = train_x[col].astype(dtype)
        val_x[col] = val_x[col].astype(dtype)
        test_x[col] = test_x[col].astype(dtype)

    feature_names = list(train_x.columns)
    return train_x, val_x, test_x, feature_names, categorical
