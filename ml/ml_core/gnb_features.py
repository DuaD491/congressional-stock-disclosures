"""Gaussian Naive Bayes feature engineering (candidate variants, off by default).

GaussianNB makes two strong assumptions that the current default matrix
violates:

1. Each feature is per-class Gaussian. Several features are right-skewed counts
   or dollar amounts (trade size, disclosure delay, prior-trade counts), so the
   per-class normal is mis-specified and the tail dominates the likelihood.
2. Features are conditionally independent given the class. Several features are
   near-duplicates (e.g. the disclosure- and trade-side politician features
   correlate ~0.99), so NB double-counts the same evidence and becomes
   over-confident.

This module builds GNB-specific design matrices that address (1) with monotone
``log1p`` transforms on the skewed non-negative features and (2) by dropping one
member of each highly-correlated pair. Both are model-appropriate for NB.

Important: per-feature *scaling* is inert for GaussianNB. NB estimates a
per-feature, per-class mean and variance, so any affine transform x -> a*x + b
leaves the class log-odds unchanged (exactly so for pure NB / var_smoothing=0;
sklearn's default ties a tiny global epsilon to the max column variance, so a
large rescale perturbs scores only negligibly on standardized inputs). Either
way, scaling is not a usable weighting mechanism for NB. Only NON-linear
transforms (log1p, discretization) and feature inclusion/exclusion change NB,
which is why this module uses log1p and de-duplication rather than weights or
scales.

Nothing here runs by default. The generic ``build_design_matrices`` used by the
other models and the existing headline pipelines is untouched; these variants
are candidates to be selected ONLY on rolling inner-validation folds.
"""
import numpy as np
import pandas as pd

from ml_core.design import _one_hot, _standardize
from ml_core.feature_config import (
    BASE_NUMERIC_COLS,
    DEFAULT_CATEGORICAL_COLS,
    MOMENTUM_SEPARATE_COLS,
)

# Skewed, non-negative features where a per-class Gaussian is a poor fit and a
# variance-stabilizing log1p helps. Return/momentum features can be negative and
# are left untransformed.
GNB_LOG1P_COLS = (
    "trade_size_mid_usd",
    "disclosure_delay_days",
    "ticker_prior_trades_1y",
    "co_trade_count_5d_public_known",
    "politician_prior_known_trades_disclosure",
    "politician_prior_known_trades_trade",
    "active_committee_count_trade_date",
    "committee_sector_match_count",
)

# Zero-inflated count features need two pieces of information: whether the
# count is zero at all, and the magnitude among nonzero observations. The
# binary flag models the spike at zero; log1p(count) stabilizes the positive
# tail. Tiny committee counts are deliberately excluded because their existing
# binary/categorical encodings already carry the zero/nonzero distinction.
GNB_ZERO_INFLATED_COUNT_COLS = (
    "ticker_prior_trades_1y",
    "co_trade_count_5d_public_known",
    "politician_prior_known_trades_disclosure",
    "politician_prior_known_trades_trade",
)
GNB_ZERO_FLAG_LOG1P_COLS = (
    "trade_size_mid_usd",
    "disclosure_delay_days",
    *GNB_ZERO_INFLATED_COUNT_COLS,
)

# One member of each highly-correlated group is dropped (|r| from
# ml_feature_correlation_model_pearson_pairs.csv shown in comments). The kept
# member is the more interpretable / target-aligned one.
GNB_DROP_REDUNDANT_NUMERIC = (
    "politician_skill_score_trade",            # r=0.99 with _disclosure
    "politician_prior_known_trades_trade",     # r=0.998 with _disclosure
    "has_committee_sector_match",              # r=0.96 with committee_sector_match_count
    "pre_5d_return",                           # r=0.88 with excess_mom_5d
    "pre_20d_return",                          # r=0.88 with excess_mom_20d
)
GNB_DROP_REDUNDANT_CATEGORICAL = (
    "committee_sector_match_level",            # one-hot duplicates the count signal
)

# The four politician-history features. Permutation importance for the GNB
# top-decile objective is near zero / negative, so dropping them is a clean
# ablation candidate.
GNB_POLITICIAN_COLS = (
    "politician_skill_score_disclosure",
    "politician_skill_score_trade",
    "politician_prior_known_trades_disclosure",
    "politician_prior_known_trades_trade",
)

# Features that require the traded company's sector classification.  The
# active committee count is deliberately excluded because it depends only on
# dated committee membership, not on company metadata.
GNB_SECTOR_MATCH_NUMERIC_COLS = (
    "committee_sector_match_count",
    "has_committee_sector_match",
)
GNB_SECTOR_MATCH_CATEGORICAL_COLS = (
    "committee_sector_match_level",
)


def _base_numeric() -> list[str]:
    return [*BASE_NUMERIC_COLS, *MOMENTUM_SEPARATE_COLS]


def _variant_columns(
    variant: str,
) -> tuple[list[str], list[str], tuple[str, ...], tuple[str, ...]]:
    """Return numeric, categorical, log1p, and zero-indicator source columns."""
    numeric = _base_numeric()
    categorical = list(DEFAULT_CATEGORICAL_COLS)
    log1p_cols: tuple[str, ...] = ()
    zero_indicator_cols: tuple[str, ...] = ()

    if variant == "baseline":
        # Reference: reproduce the GNB feature set the generic matrix feeds,
        # with no transforms. Used as the A/B control.
        return numeric, categorical, (), ()

    duplication_variants = {
        "log1p_dup_committee_3",
        "log1p_dup_disclosure_2",
        "log1p_dup_ticker_2",
        "log1p_dup_3_2_2",
        "log1p_dup_3_2_2_no_one_hot",
        "log1p_dup_3_2_2_no_committee_level",
        "log1p_dup_3_2_2_cyclical_month",
    }

    if variant in (
        "log1p",
        "log1p_auc_max",
        "decorrelated",
        "decorrelated_no_politician",
        *duplication_variants,
    ):
        log1p_cols = GNB_LOG1P_COLS

    if variant == "log1p_zero_flags":
        log1p_cols = GNB_ZERO_FLAG_LOG1P_COLS
        zero_indicator_cols = GNB_ZERO_INFLATED_COUNT_COLS
        numeric.extend(f"{col}_nonzero" for col in zero_indicator_cols)

    if variant in ("decorrelated", "decorrelated_no_politician"):
        numeric = [c for c in numeric if c not in GNB_DROP_REDUNDANT_NUMERIC]
        categorical = [c for c in categorical if c not in GNB_DROP_REDUNDANT_CATEGORICAL]

    if variant in ("log1p_auc_max", "log1p_dup_3_2_2_no_one_hot"):
        # AUC-oriented: drop the one-hot categoricals (12 collinear filed_month
        # dummies + the committee-level one-hot). They are Gaussian-mis-specified
        # 0/1 columns whose bulk noise depresses AUC; removing them raises mean
        # AUC but costs top-decile excess (the categorical signal concentrates
        # at the top). Numeric features are kept (decorrelation lowered AUC).
        categorical = [
            c
            for c in categorical
            if c not in {"filed_month", "committee_sector_match_level"}
        ]

    if variant == "log1p_dup_3_2_2_no_committee_level":
        categorical = [
            c
            for c in categorical
            if c != "committee_sector_match_level"
        ]

    if variant == "log1p_dup_3_2_2_cyclical_month":
        categorical = [c for c in categorical if c != "filed_month"]
        numeric.extend(["filed_month_sin", "filed_month_cos"])

    if variant == "decorrelated_no_politician":
        numeric = [c for c in numeric if c not in GNB_POLITICIAN_COLS]

    if variant not in (
        "baseline",
        "log1p",
        "log1p_auc_max",
        "log1p_zero_flags",
        "decorrelated",
        "decorrelated_no_politician",
        *duplication_variants,
    ):
        raise ValueError(f"unknown GNB variant: {variant!r}")

    # Only log1p columns that survive de-duplication.
    log1p_cols = tuple(c for c in log1p_cols if c in numeric)
    zero_indicator_cols = tuple(
        c for c in zero_indicator_cols if f"{c}_nonzero" in numeric
    )
    return numeric, categorical, log1p_cols, zero_indicator_cols


GNB_VARIANTS = (
    "baseline",
    "log1p",
    "log1p_auc_max",
    "log1p_zero_flags",
    "decorrelated",
    "decorrelated_no_politician",
)

# Intentional likelihood-weighting experiments built on the successful log1p
# candidate. Values are TOTAL copies, including the original feature. For
# example, 3 means the original standardized column plus two exact duplicates.
# This deliberately violates Naive Bayes' independence assumption and must
# remain an experimental candidate rather than a default.
GNB_DUPLICATION_TOTAL_COPIES = {
    "log1p_dup_committee_3": {
        "committee_sector_match_count": 3,
    },
    "log1p_dup_disclosure_2": {
        "disclosure_delay_days": 2,
    },
    "log1p_dup_ticker_2": {
        "ticker_prior_trades_1y": 2,
    },
    "log1p_dup_3_2_2": {
        "committee_sector_match_count": 3,
        "disclosure_delay_days": 2,
        "ticker_prior_trades_1y": 2,
    },
    "log1p_dup_3_2_2_no_one_hot": {
        "committee_sector_match_count": 3,
        "disclosure_delay_days": 2,
        "ticker_prior_trades_1y": 2,
    },
    "log1p_dup_3_2_2_no_committee_level": {
        "committee_sector_match_count": 3,
        "disclosure_delay_days": 2,
        "ticker_prior_trades_1y": 2,
    },
    "log1p_dup_3_2_2_cyclical_month": {
        "committee_sector_match_count": 3,
        "disclosure_delay_days": 2,
        "ticker_prior_trades_1y": 2,
    },
}
GNB_DUPLICATION_VARIANTS = tuple(GNB_DUPLICATION_TOTAL_COPIES)
GNB_MATRIX_VARIANTS = (*GNB_VARIANTS, *GNB_DUPLICATION_VARIANTS)

# Fixed score-level ensembles. Each component is trained independently on its
# own matrix. Raw ensembles average positive-class probabilities; rank
# ensembles average training-reference percentile ranks of component log-odds.
# We keep all weights fixed so outer test years cannot tune the blend.
GNB_SCORE_ENSEMBLE_COMPONENTS = {
    "ensemble_baseline_dup_3_2_2": (
        "baseline",
        "log1p_dup_3_2_2",
    ),
    "rank_ensemble_baseline_log1p": (
        "baseline",
        "log1p",
    ),
    "rank_ensemble_baseline_dup_3_2_2": (
        "baseline",
        "log1p_dup_3_2_2",
    ),
}
GNB_RANK_ENSEMBLE_VARIANTS = (
    "rank_ensemble_baseline_log1p",
    "rank_ensemble_baseline_dup_3_2_2",
)
GNB_SCORE_ENSEMBLE_VARIANTS = tuple(GNB_SCORE_ENSEMBLE_COMPONENTS)
GNB_ALL_VARIANTS = (
    *GNB_MATRIX_VARIANTS,
    *GNB_SCORE_ENSEMBLE_VARIANTS,
)

# Current research candidate after the 2026-06-15 nested and fixed
# comparisons. Keep GNB_VARIANTS unchanged so concluded experiments remain
# reproducible; new ensemble work should import this explicit choice.
GNB_RESEARCH_VARIANT = "log1p"


def apply_gnb_transforms(
    frame: pd.DataFrame,
    log1p_cols: tuple[str, ...],
    zero_indicator_cols: tuple[str, ...] = (),
) -> pd.DataFrame:
    """Return a copy with ``log1p`` applied to the given non-negative columns.

    Negative finite values indicate a data/feature-contract error and raise
    instead of being silently clipped. NaNs are preserved (the standardizer
    mean-imputes them afterwards). For zero-inflated count sources, a
    ``<column>_nonzero`` indicator is added before the magnitude is logged.
    """
    data = frame.copy()
    if "filed_month" in data.columns:
        month = pd.to_numeric(data["filed_month"], errors="coerce").fillna(1.0)
        data["filed_month_sin"] = np.sin(2.0 * np.pi * month / 12.0)
        data["filed_month_cos"] = np.cos(2.0 * np.pi * month / 12.0)
    for col in zero_indicator_cols:
        if col in data.columns:
            values = pd.to_numeric(data[col], errors="coerce")
            negative = values.notna() & values.lt(0.0)
            if negative.any():
                raise ValueError(
                    f"{col} contains {int(negative.sum())} negative value(s); "
                    "GNB zero-inflated count features must be non-negative"
                )
            data[f"{col}_nonzero"] = values.gt(0.0).astype(float)
    for col in log1p_cols:
        if col in data.columns:
            values = pd.to_numeric(data[col], errors="coerce")
            negative = values.notna() & values.lt(0.0)
            if negative.any():
                raise ValueError(
                    f"{col} contains {int(negative.sum())} negative value(s); "
                    "GNB log1p features must be non-negative"
                )
            data[col] = np.log1p(values)
    return data


def _duplicate_gnb_columns(frame: pd.DataFrame, variant: str) -> pd.DataFrame:
    """Append exact feature copies for an intentional weighted-GNB variant."""
    copies = GNB_DUPLICATION_TOTAL_COPIES.get(variant, {})
    if not copies:
        return frame
    out = frame.copy()
    for col, total_copies in copies.items():
        if col not in out.columns:
            raise ValueError(f"cannot duplicate missing GNB feature: {col}")
        if total_copies < 1:
            raise ValueError(f"total copies must be >= 1 for {col}")
        for copy_number in range(2, total_copies + 1):
            out[f"{col}__copy_{copy_number}"] = out[col]
    return out


def build_gnb_design_matrices(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
    *,
    variant: str = "baseline",
    extra_numeric_cols: tuple[str, ...] = (),
    drop_numeric_cols: tuple[str, ...] = (),
    drop_categorical_cols: tuple[str, ...] = (),
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """GNB design matrices for a variant: log1p transform -> train-stat z-score
    -> one-hot categoricals aligned to train. No intercept column (GNB does not
    need one; the generic pipeline also drops it before fitting GNB).

    ``extra_numeric_cols`` appends already-present numeric feature columns.
    The two drop arguments support focused ablations while both default to no
    change, so existing callers are unaffected.
    """
    numeric, categorical, log1p_cols, zero_indicator_cols = _variant_columns(variant)
    if extra_numeric_cols:
        numeric = [*numeric, *[c for c in extra_numeric_cols if c not in numeric]]
    if drop_numeric_cols:
        numeric = [c for c in numeric if c not in drop_numeric_cols]
        log1p_cols = tuple(c for c in log1p_cols if c in numeric)
        zero_indicator_cols = tuple(
            c for c in zero_indicator_cols if f"{c}_nonzero" in numeric
        )
    if drop_categorical_cols:
        categorical = [c for c in categorical if c not in drop_categorical_cols]

    t = apply_gnb_transforms(train, log1p_cols, zero_indicator_cols)
    v = apply_gnb_transforms(val, log1p_cols, zero_indicator_cols)
    s = apply_gnb_transforms(test, log1p_cols, zero_indicator_cols)

    train_num, val_num, test_num = _standardize(
        t[numeric].astype(float), v[numeric].astype(float), s[numeric].astype(float)
    )
    if categorical:
        train_cat, val_cat, test_cat = _one_hot(t, v, s, categorical)
    else:
        train_cat = pd.DataFrame(index=t.index)
        val_cat = pd.DataFrame(index=v.index)
        test_cat = pd.DataFrame(index=s.index)

    train_x = pd.concat([train_num, train_cat], axis=1)
    val_x = pd.concat([val_num, val_cat], axis=1)
    test_x = pd.concat([test_num, test_cat], axis=1)
    train_x = _duplicate_gnb_columns(train_x, variant)
    val_x = _duplicate_gnb_columns(val_x, variant)
    test_x = _duplicate_gnb_columns(test_x, variant)
    return (
        train_x.to_numpy(dtype=float),
        val_x.to_numpy(dtype=float),
        test_x.to_numpy(dtype=float),
        train_x.columns.tolist(),
    )
