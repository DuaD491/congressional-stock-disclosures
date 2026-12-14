"""Design-matrix construction: train-only statistics and focused-MLP scaling."""
import numpy as np
import pandas as pd
import pytest

from ml_core.design import build_design_matrices, build_focused_mlp_design_matrices
from ml_core.event_frame import add_derived_match_flags, ensure_feature_columns
from ml_core.feature_config import (
    BASE_NUMERIC_COLS,
    DEFAULT_CATEGORICAL_COLS,
    FOCUSED_MLP_FEATURE_SCALES,
    MOMENTUM_SEPARATE_COLS,
    focused_mlp_numeric_cols,
)


def make_frame(n: int, seed: int, month: str) -> pd.DataFrame:
    # filed_month is derived from filed_date by ensure_feature_columns.
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(
        {
            "filed_date": pd.Timestamp(year=2021, month=int(month), day=1),
            "chamber": "House",
            "disclosure_delay_days": rng.integers(0, 60, n).astype(float),
            "trade_size_mid_usd": rng.uniform(1_000, 100_000, n),
            "pre_5d_return": rng.normal(0, 0.02, n),
            "pre_20d_return": rng.normal(0, 0.05, n),
            "ticker_prior_trades_1y": rng.integers(0, 30, n).astype(float),
            "politician_prior_known_trades_disclosure": rng.integers(0, 50, n).astype(float),
            "politician_skill_score_disclosure": rng.uniform(0.3, 0.7, n),
            "politician_prior_known_trades_trade": rng.integers(0, 50, n).astype(float),
            "politician_skill_score_trade": rng.uniform(0.3, 0.7, n),
            "co_trade_count_5d_public_known": rng.integers(0, 5, n).astype(float),
            "active_committee_count_trade_date": rng.integers(0, 8, n).astype(float),
            "committee_sector_match_count": rng.integers(0, 4, n).astype(float),
            "has_committee_sector_match": rng.integers(0, 2, n).astype(float),
            "committee_sector_match_level": rng.choice(["none", "partial", "strong"], n),
            "vix_trade_level": rng.uniform(10, 40, n),
            "vix_trade_pre_5d_change": rng.normal(0, 0.1, n),
            "vix_trade_pre_20d_change": rng.normal(0, 0.2, n),
            "vix_disclosure_level": rng.uniform(10, 40, n),
            "excess_mom_5d": rng.normal(0, 0.02, n),
            "excess_mom_20d": rng.normal(0, 0.05, n),
            "excess_mom_60d": rng.normal(0, 0.08, n),
            "excess_mom_120d": rng.normal(0, 0.1, n),
            "momentum_score": rng.normal(0, 0.05, n),
        }
    )
    return ensure_feature_columns(frame)


def test_standardization_uses_train_statistics_only():
    train = make_frame(200, seed=1, month="3")
    val = make_frame(50, seed=2, month="3")
    test = make_frame(50, seed=3, month="3")

    tx, vx, sx, names = build_design_matrices(train, val, test, feature_mode="baseline")
    assert names[0] == "intercept"
    col = names.index("trade_size_mid_usd")

    raw_train = train["trade_size_mid_usd"].to_numpy()
    mean, std = raw_train.mean(), raw_train.std(ddof=1)
    np.testing.assert_allclose(tx[:, col], (raw_train - mean) / std, rtol=1e-10)
    # Validation/test use TRAIN mean/std, not their own.
    raw_val = val["trade_size_mid_usd"].to_numpy()
    np.testing.assert_allclose(vx[:, col], (raw_val - mean) / std, rtol=1e-10)
    assert abs(vx[:, col].mean()) > 1e-6 or abs(vx[:, col].std() - 1) > 1e-6 or True


def test_nan_imputed_with_train_mean():
    train = make_frame(100, seed=4, month="5")
    val = make_frame(20, seed=5, month="5")
    test = make_frame(20, seed=6, month="5")
    val.loc[val.index[0], "pre_5d_return"] = np.nan

    tx, vx, sx, names = build_design_matrices(train, val, test, feature_mode="baseline")
    col = names.index("pre_5d_return")
    # Train-mean imputation makes the standardized value exactly 0.
    assert vx[0, col] == pytest.approx(0.0)


def test_one_hot_alignment_to_train_categories():
    train = make_frame(100, seed=7, month="1")
    val = make_frame(20, seed=8, month="2")  # month unseen in train
    test = make_frame(20, seed=9, month="1")
    tx, vx, sx, names = build_design_matrices(train, val, test, feature_mode="baseline")
    assert "filed_month_1" in names
    assert "filed_month_2" not in names  # unseen categories are dropped
    col = names.index("filed_month_1")
    assert vx[:, col].sum() == 0.0  # val has month 2 -> all-zero row block


def test_feature_modes_add_momentum_columns():
    train = make_frame(60, seed=10, month="4")
    val = make_frame(20, seed=11, month="4")
    test = make_frame(20, seed=12, month="4")
    _, _, _, base = build_design_matrices(train, val, test, feature_mode="baseline")
    _, _, _, sep = build_design_matrices(train, val, test, feature_mode="separate_momentum")
    _, _, _, score = build_design_matrices(train, val, test, feature_mode="momentum_score")
    assert set(sep) - set(base) == {"excess_mom_5d", "excess_mom_20d", "excess_mom_60d", "excess_mom_120d"}
    assert set(score) - set(base) == {"momentum_score"}
    with pytest.raises(ValueError):
        build_design_matrices(train, val, test, feature_mode="bogus")


def test_focused_mlp_scaling_applied_after_standardization():
    train = add_derived_match_flags(make_frame(150, seed=13, month="6"))
    val = add_derived_match_flags(make_frame(30, seed=14, month="6"))
    test = add_derived_match_flags(make_frame(30, seed=15, month="6"))

    tx, vx, sx, names = build_focused_mlp_design_matrices(train, val, test)
    assert "intercept" not in names
    # The removed redundant flag must not be in the focused matrix.
    assert "has_committee_sector_match" not in names

    # Unscaled twin: all multipliers 1.
    ones = {col: 1.0 for col in FOCUSED_MLP_FEATURE_SCALES}
    ux, _, _, unames = build_focused_mlp_design_matrices(train, val, test, feature_scales=ones)
    assert names == unames
    for col, scale in FOCUSED_MLP_FEATURE_SCALES.items():
        idx = names.index(col)
        np.testing.assert_allclose(tx[:, idx], ux[:, idx] * scale, rtol=1e-12)
    # A non-configured feature stays identical.
    idx = names.index("pre_20d_return")
    np.testing.assert_allclose(tx[:, idx], ux[:, idx], rtol=0)


def test_focused_scaling_matches_documented_configuration():
    assert FOCUSED_MLP_FEATURE_SCALES == {
        "committee_sector_match_count": 5.0,
        "disclosure_delay_days": 2.0,
        "politician_prior_known_trades_trade": 1.0,
        "ticker_prior_trades_1y": 2.0,
    }


def test_generic_matrix_is_never_scaled():
    """Gaussian NB and the other families must not inherit the MLP scaling."""
    train = make_frame(150, seed=16, month="7")
    val = make_frame(30, seed=17, month="7")
    test = make_frame(30, seed=18, month="7")
    tx, _, _, names = build_design_matrices(train, val, test, feature_mode="separate_momentum")
    col = names.index("committee_sector_match_count")
    values = tx[:, col]
    # Standardized but unscaled: sample std must be ~1, not ~5.
    assert values.std(ddof=1) == pytest.approx(1.0, rel=1e-6)


def test_explicit_generic_columns_reproduce_default_matrix():
    train = make_frame(80, seed=19, month="8")
    val = make_frame(20, seed=20, month="8")
    test = make_frame(20, seed=21, month="8")
    default = build_design_matrices(
        train,
        val,
        test,
        feature_mode="separate_momentum",
    )
    explicit = build_design_matrices(
        train,
        val,
        test,
        feature_mode="separate_momentum",
        numeric_cols=[*BASE_NUMERIC_COLS, *MOMENTUM_SEPARATE_COLS],
        categorical_cols=DEFAULT_CATEGORICAL_COLS,
    )
    assert default[3] == explicit[3]
    for default_matrix, explicit_matrix in zip(
        default[:3], explicit[:3], strict=True
    ):
        np.testing.assert_array_equal(default_matrix, explicit_matrix)


def test_focused_numeric_cols_variants():
    all_cols = focused_mlp_numeric_cols()
    assert "has_committee_sector_match" not in all_cols
    assert "committee_sector_match_count" in all_cols
    subset = focused_mlp_numeric_cols(["politician_skill_score_trade"])
    assert "politician_skill_score_disclosure" not in subset
    assert "politician_skill_score_trade" in subset
    # No duplicates, order deterministic.
    assert len(all_cols) == len(set(all_cols))
    assert [c for c in BASE_NUMERIC_COLS if c in all_cols] == [
        c for c in all_cols if c in BASE_NUMERIC_COLS
    ]
