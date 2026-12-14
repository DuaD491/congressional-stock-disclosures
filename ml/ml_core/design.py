"""Design-matrix construction.

Two builders exist:

- ``build_design_matrices`` -- the generic matrix used by every model family.
  Numeric features are standardized with train-set statistics (mean impute,
  z-score), categoricals are one-hot encoded against the train columns, and
  an intercept column is prepended (sklearn callers strip it with
  ``x[:, 1:]``).

- ``build_focused_mlp_design_matrices`` -- the focused Shallow-MLP matrix:
  a reduced numeric column set, ``filed_month`` as the only categorical, no
  intercept, and per-feature post-standardization scaling from
  ``feature_config.FOCUSED_MLP_FEATURE_SCALES``. Only the shallow MLP uses
  this matrix; other model families must not inherit the scaling.
"""
import numpy as np
import pandas as pd

from ml_core.feature_config import (
    BASE_NUMERIC_COLS,
    DEFAULT_CATEGORICAL_COLS,
    FEATURE_MODES,
    FOCUSED_MLP_FEATURE_SCALES,
    MOMENTUM_SCORE_COLS,
    MOMENTUM_SEPARATE_COLS,
    focused_mlp_numeric_cols,
)


def _standardize(
    train_num: pd.DataFrame,
    val_num: pd.DataFrame,
    test_num: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Mean-impute and z-score using train-set statistics only."""
    means = train_num.mean().fillna(0.0)
    stds = train_num.std().replace(0.0, 1.0).fillna(1.0)
    train_num = ((train_num.fillna(means) - means) / stds).fillna(0.0)
    val_num = ((val_num.fillna(means) - means) / stds).fillna(0.0)
    test_num = ((test_num.fillna(means) - means) / stds).fillna(0.0)
    return train_num, val_num, test_num


def _one_hot(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
    categorical_cols: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_cat = pd.get_dummies(train[categorical_cols], dtype=float)
    val_cat = pd.get_dummies(val[categorical_cols], dtype=float)
    test_cat = pd.get_dummies(test[categorical_cols], dtype=float)
    val_cat = val_cat.reindex(columns=train_cat.columns, fill_value=0.0)
    test_cat = test_cat.reindex(columns=train_cat.columns, fill_value=0.0)
    return train_cat, val_cat, test_cat


def build_design_matrices(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
    *,
    feature_mode: str = "baseline",
    numeric_cols: list[str] | None = None,
    categorical_cols: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Generic standardized matrix with intercept column prepended.

    Optional column lists support focused feature comparisons while preserving
    the default matrix when they are omitted. A custom numeric list must
    include its intended momentum columns explicitly.
    """
    if feature_mode not in FEATURE_MODES:
        raise ValueError(f"Unknown feature_mode={feature_mode!r}")

    if numeric_cols is None:
        numeric_cols = list(BASE_NUMERIC_COLS)
        if feature_mode == "separate_momentum":
            numeric_cols.extend(MOMENTUM_SEPARATE_COLS)
        elif feature_mode == "momentum_score":
            numeric_cols.extend(MOMENTUM_SCORE_COLS)
    else:
        numeric_cols = list(numeric_cols)
    if categorical_cols is None:
        categorical_cols = list(DEFAULT_CATEGORICAL_COLS)
    else:
        categorical_cols = list(categorical_cols)

    train_num, val_num, test_num = _standardize(
        train[numeric_cols].astype(float),
        val[numeric_cols].astype(float),
        test[numeric_cols].astype(float),
    )
    train_cat, val_cat, test_cat = _one_hot(
        train,
        val,
        test,
        categorical_cols,
    )

    train_x = pd.concat([train_num, train_cat], axis=1)
    val_x = pd.concat([val_num, val_cat], axis=1)
    test_x = pd.concat([test_num, test_cat], axis=1)

    feature_names = train_x.columns.tolist()

    def with_intercept(frame: pd.DataFrame) -> np.ndarray:
        arr = frame.to_numpy(dtype=float)
        intercept = np.ones((len(frame), 1), dtype=float)
        return np.hstack([intercept, arr])

    return (
        with_intercept(train_x),
        with_intercept(val_x),
        with_intercept(test_x),
        ["intercept"] + feature_names,
    )


def build_focused_mlp_design_matrices(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
    *,
    numeric_cols: list[str] | None = None,
    feature_scales: dict[str, float] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Focused Shallow-MLP matrix: scaled after standardization, no intercept.

    ``feature_scales`` maps column name to multiplier; defaults to the current
    focused configuration. Scaling experiments pass an overridden copy.
    """
    if numeric_cols is None:
        numeric_cols = focused_mlp_numeric_cols()
    if feature_scales is None:
        feature_scales = FOCUSED_MLP_FEATURE_SCALES
    categorical_cols = ["filed_month"]

    train_num, val_num, test_num = _standardize(
        train[numeric_cols].astype(float),
        val[numeric_cols].astype(float),
        test[numeric_cols].astype(float),
    )

    for frame in (train_num, val_num, test_num):
        for col, scale in feature_scales.items():
            if col in frame.columns:
                frame[col] = frame[col] * scale

    train_cat, val_cat, test_cat = _one_hot(train, val, test, categorical_cols)

    train_x = pd.concat([train_num, train_cat], axis=1)
    val_x = pd.concat([val_num, val_cat], axis=1)
    test_x = pd.concat([test_num, test_cat], axis=1)
    return (
        train_x.to_numpy(dtype=float),
        val_x.to_numpy(dtype=float),
        test_x.to_numpy(dtype=float),
        train_x.columns.tolist(),
    )
