"""Tests for the GaussianNB feature-engineering variants.

Anchors:
  - GaussianNB is invariant to per-feature affine scaling (why we use log1p,
    not weights/scales);
  - log1p is a real (non-affine) change that NB does respond to;
  - the de-duplication and ablation variants drop the intended columns and
    nothing else;
  - the GNB builder does not alter the generic matrix used by other models.
"""
import numpy as np
import pandas as pd
import pytest
from sklearn.naive_bayes import GaussianNB

from ml_core.design import build_design_matrices
from ml_core.event_frame import ensure_feature_columns
from ml_core.gnb_features import (
    GNB_DUPLICATION_TOTAL_COPIES,
    GNB_DUPLICATION_VARIANTS,
    GNB_MATRIX_VARIANTS,
    GNB_POLITICIAN_COLS,
    GNB_RESEARCH_VARIANT,
    GNB_SECTOR_MATCH_CATEGORICAL_COLS,
    GNB_SECTOR_MATCH_NUMERIC_COLS,
    GNB_VARIANTS,
    GNB_ZERO_INFLATED_COUNT_COLS,
    apply_gnb_transforms,
    build_gnb_design_matrices,
)
from ml_core.models import score_model


def make_frame(n: int, seed: int, month: str) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    # Spread filings across the year so filed_month is not a constant column.
    filed = pd.Timestamp(year=2021, month=1, day=1) + pd.to_timedelta(rng.integers(0, 360, n), unit="D")
    frame = pd.DataFrame(
        {
            "filed_date": filed,
            "chamber": "House",
            "disclosure_delay_days": rng.integers(0, 60, n).astype(float),
            # Right-skewed like real disclosed trade sizes (log-normal).
            "trade_size_mid_usd": rng.lognormal(mean=11.0, sigma=1.5, size=n),
            "pre_5d_return": rng.normal(0, 0.02, n),
            "pre_20d_return": rng.normal(0, 0.05, n),
            "ticker_prior_trades_1y": rng.integers(0, 40, n).astype(float),
            "politician_prior_known_trades_disclosure": rng.integers(0, 80, n).astype(float),
            "politician_skill_score_disclosure": rng.uniform(0.3, 0.7, n),
            "politician_prior_known_trades_trade": rng.integers(0, 80, n).astype(float),
            "politician_skill_score_trade": rng.uniform(0.3, 0.7, n),
            "co_trade_count_5d_public_known": rng.integers(0, 6, n).astype(float),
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
            "label_excess_20d": rng.integers(0, 2, n),
        }
    )
    return ensure_feature_columns(frame)


def _splits():
    return make_frame(300, 1, "3"), make_frame(80, 2, "3"), make_frame(80, 3, "3")


# --- the core justification: scaling is inert, log1p is not ------------------

def test_gaussian_nb_exactly_invariant_to_affine_scaling_continuous():
    # Pure GaussianNB (var_smoothing=0) on continuous features is EXACTLY
    # invariant to per-feature affine scaling: a feature's per-class mean and
    # variance scale together, the squared z-term is unchanged, and the log(var)
    # term shifts both classes equally so it cancels in the posterior. This is
    # the core reason scaling is not a real weighting mechanism for NB.
    rng = np.random.default_rng(0)
    x = rng.normal(size=(300, 5))
    y = rng.integers(0, 2, size=300)
    xt = rng.normal(size=(60, 5))
    base = score_model(GaussianNB(var_smoothing=0.0).fit(x, y), xt)
    sx = x.copy(); sx[:, 0] *= 1000.0
    sxt = xt.copy(); sxt[:, 0] *= 1000.0
    scaled = score_model(GaussianNB(var_smoothing=0.0).fit(sx, y), sxt)
    np.testing.assert_allclose(base, scaled, rtol=1e-9, atol=1e-9)


def test_gaussian_nb_scaling_is_negligible_on_pipeline_matrix():
    # On the real (standardized) pipeline matrix with sklearn's default
    # var_smoothing, applying a focused-style 5x scale to a feature changes NB
    # scores negligibly -- i.e. the documented 5x/2x/2x scaling is effectively
    # inert for Gaussian NB.
    train, val, test = _splits()
    y = train["label_excess_20d"].to_numpy(int)
    tx, _, sx, names = build_design_matrices(train, val, test, feature_mode="separate_momentum")
    tx, sx = tx[:, 1:], sx[:, 1:]
    col = names[1:].index("committee_sector_match_count")
    stx = tx.copy(); stx[:, col] *= 5.0
    ssx = sx.copy(); ssx[:, col] *= 5.0
    base = score_model(GaussianNB().fit(tx, y), sx)
    scaled = score_model(GaussianNB().fit(stx, y), ssx)
    np.testing.assert_allclose(base, scaled, rtol=1e-6, atol=1e-6)


def test_log1p_changes_gaussian_nb_scores():
    train, val, test = _splits()
    y = train["label_excess_20d"].to_numpy(int)
    base_tx, _, base_sx, _ = build_gnb_design_matrices(train, val, test, variant="baseline")
    log_tx, _, log_sx, _ = build_gnb_design_matrices(train, val, test, variant="log1p")
    base = score_model(GaussianNB().fit(base_tx, y), base_sx)
    logged = score_model(GaussianNB().fit(log_tx, y), log_sx)
    # log1p is non-affine, so NB scores must differ.
    assert not np.allclose(base, logged)


def test_log1p_reduces_skew_of_trade_size():
    train, _, _ = _splits()
    raw_skew = pd.Series(train["trade_size_mid_usd"]).skew()
    logged = apply_gnb_transforms(train, ("trade_size_mid_usd",))
    log_skew = pd.Series(logged["trade_size_mid_usd"]).skew()
    assert abs(log_skew) < abs(raw_skew)


def test_log1p_rejects_negative_values_in_nonnegative_features():
    train, _, _ = _splits()
    train.loc[train.index[0], "trade_size_mid_usd"] = -1.0
    with pytest.raises(ValueError, match="trade_size_mid_usd contains 1 negative"):
        apply_gnb_transforms(train, ("trade_size_mid_usd",))


def test_zero_inflation_transform_adds_binary_nonzero_flags():
    train, _, _ = _splits()
    source = "ticker_prior_trades_1y"
    train.loc[train.index[:3], source] = [0.0, 1.0, 9.0]
    transformed = apply_gnb_transforms(
        train,
        (source,),
        (source,),
    )
    assert transformed.loc[train.index[:3], f"{source}_nonzero"].tolist() == [
        0.0,
        1.0,
        1.0,
    ]
    np.testing.assert_allclose(
        transformed.loc[train.index[:3], source].to_numpy(),
        np.log1p([0.0, 1.0, 9.0]),
    )


def test_zero_flag_variant_adds_only_expected_indicator_columns():
    train, val, test = _splits()
    _, _, _, log_names = build_gnb_design_matrices(
        train, val, test, variant="log1p"
    )
    _, _, _, flag_names = build_gnb_design_matrices(
        train, val, test, variant="log1p_zero_flags"
    )
    added = set(flag_names) - set(log_names)
    assert added == {f"{col}_nonzero" for col in GNB_ZERO_INFLATED_COUNT_COLS}
    assert "active_committee_count_trade_date_nonzero" not in flag_names
    assert "committee_sector_match_count_nonzero" not in flag_names


def test_auc_max_variant_drops_one_hots_keeps_numeric_and_log1p():
    train, val, test = _splits()
    _, _, _, log_names = build_gnb_design_matrices(train, val, test, variant="log1p")
    _, _, _, auc_names = build_gnb_design_matrices(train, val, test, variant="log1p_auc_max")
    # The only difference vs log1p is removal of the one-hot categorical columns.
    removed = set(log_names) - set(auc_names)
    assert removed
    assert all(
        c.startswith("filed_month_") or c.startswith("committee_sector_match_level")
        for c in removed
    )
    assert set(auc_names) - set(log_names) == set()  # adds nothing
    # No one-hot columns remain; numeric features (incl. correlated ones) stay.
    assert not any(
        c.startswith("filed_month_") or c.startswith("committee_sector_match_level")
        for c in auc_names
    )
    for kept in ("committee_sector_match_count", "politician_skill_score_trade", "pre_20d_return"):
        assert kept in auc_names  # decorrelation is NOT applied (it lowers AUC)


# --- variant column sets -----------------------------------------------------

def test_baseline_matches_generic_gnb_scores():
    """The 'baseline' GNB variant reproduces the generic-matrix GNB exactly, so
    later variants are measured against the real current model."""
    train, val, test = _splits()
    y = train["label_excess_20d"].to_numpy(int)
    g_tx, _, g_sx, _ = build_design_matrices(train, val, test, feature_mode="separate_momentum")
    b_tx, _, b_sx, _ = build_gnb_design_matrices(train, val, test, variant="baseline")
    generic = score_model(GaussianNB().fit(g_tx[:, 1:], y), g_sx[:, 1:])
    baseline = score_model(GaussianNB().fit(b_tx, y), b_sx)
    np.testing.assert_allclose(generic, baseline, rtol=1e-9, atol=1e-9)


def test_decorrelated_drops_redundant_twins_only():
    train, val, test = _splits()
    _, _, _, base_names = build_gnb_design_matrices(train, val, test, variant="log1p")
    _, _, _, dec_names = build_gnb_design_matrices(train, val, test, variant="decorrelated")
    removed = set(base_names) - set(dec_names)
    assert {"politician_skill_score_trade", "politician_prior_known_trades_trade",
            "has_committee_sector_match", "pre_5d_return", "pre_20d_return"} <= removed
    # Kept members of each correlated pair survive.
    assert "politician_skill_score_disclosure" in dec_names
    assert "committee_sector_match_count" in dec_names
    assert "excess_mom_5d" in dec_names and "excess_mom_20d" in dec_names
    # committee_sector_match_level one-hots are dropped.
    assert not any(c.startswith("committee_sector_match_level") for c in dec_names)


def test_no_politician_variant_drops_all_politician_features():
    train, val, test = _splits()
    _, _, _, names = build_gnb_design_matrices(train, val, test, variant="decorrelated_no_politician")
    assert not any(c in GNB_POLITICIAN_COLS for c in names)


def test_sector_match_ablation_drops_only_sector_dependent_features():
    train, val, test = _splits()
    _, _, _, baseline_names = build_gnb_design_matrices(
        train, val, test, variant="baseline"
    )
    _, _, _, ablated_names = build_gnb_design_matrices(
        train,
        val,
        test,
        variant="baseline",
        drop_numeric_cols=GNB_SECTOR_MATCH_NUMERIC_COLS,
        drop_categorical_cols=GNB_SECTOR_MATCH_CATEGORICAL_COLS,
    )

    removed = set(baseline_names) - set(ablated_names)
    assert set(GNB_SECTOR_MATCH_NUMERIC_COLS) <= removed
    assert any(
        name.startswith("committee_sector_match_level") for name in removed
    )
    assert "active_committee_count_trade_date" in ablated_names
    assert set(ablated_names) - set(baseline_names) == set()


def test_all_variants_build_and_are_finite():
    train, val, test = _splits()
    for variant in GNB_MATRIX_VARIANTS:
        tx, vx, sx, names = build_gnb_design_matrices(train, val, test, variant=variant)
        assert tx.shape[1] == len(names) and np.isfinite(tx).all()
        assert vx.shape[1] == len(names) and sx.shape[1] == len(names)


@pytest.mark.parametrize(
    ("variant", "source", "total_copies"),
    [
        ("log1p_dup_committee_3", "committee_sector_match_count", 3),
        ("log1p_dup_disclosure_2", "disclosure_delay_days", 2),
        ("log1p_dup_ticker_2", "ticker_prior_trades_1y", 2),
    ],
)
def test_duplication_variants_use_total_copy_semantics(
    variant, source, total_copies
):
    train, val, test = _splits()
    tx, vx, sx, names = build_gnb_design_matrices(
        train, val, test, variant=variant
    )
    source_index = names.index(source)
    copy_names = [
        f"{source}__copy_{copy_number}"
        for copy_number in range(2, total_copies + 1)
    ]
    assert sum(name == source or name in copy_names for name in names) == total_copies
    for copy_name in copy_names:
        copy_index = names.index(copy_name)
        np.testing.assert_array_equal(tx[:, source_index], tx[:, copy_index])
        np.testing.assert_array_equal(vx[:, source_index], vx[:, copy_index])
        np.testing.assert_array_equal(sx[:, source_index], sx[:, copy_index])


def test_combined_duplication_variant_is_three_two_two():
    train, val, test = _splits()
    _, _, _, log_names = build_gnb_design_matrices(
        train, val, test, variant="log1p"
    )
    _, _, _, names = build_gnb_design_matrices(
        train, val, test, variant="log1p_dup_3_2_2"
    )
    assert len(names) == len(log_names) + 4
    assert GNB_DUPLICATION_TOTAL_COPIES["log1p_dup_3_2_2"] == {
        "committee_sector_match_count": 3,
        "disclosure_delay_days": 2,
        "ticker_prior_trades_1y": 2,
    }
    assert set(GNB_DUPLICATION_VARIANTS) <= set(GNB_MATRIX_VARIANTS)


def test_combined_duplication_no_one_hot_removes_month_and_committee_level():
    train, val, test = _splits()
    _, _, _, names = build_gnb_design_matrices(
        train, val, test, variant="log1p_dup_3_2_2_no_one_hot"
    )
    assert not any(name.startswith("filed_month") for name in names)
    assert not any(name.startswith("committee_sector_match_level") for name in names)
    assert sum(
        name == "committee_sector_match_count"
        or name.startswith("committee_sector_match_count__copy_")
        for name in names
    ) == 3
    assert sum(
        name == "disclosure_delay_days"
        or name.startswith("disclosure_delay_days__copy_")
        for name in names
    ) == 2
    assert sum(
        name == "ticker_prior_trades_1y"
        or name.startswith("ticker_prior_trades_1y__copy_")
        for name in names
    ) == 2


def test_combined_duplication_no_committee_level_keeps_month():
    train, val, test = _splits()
    _, _, _, names = build_gnb_design_matrices(
        train, val, test, variant="log1p_dup_3_2_2_no_committee_level"
    )
    assert any(name.startswith("filed_month") for name in names)
    assert not any(name.startswith("committee_sector_match_level") for name in names)
    assert sum(
        name == "committee_sector_match_count"
        or name.startswith("committee_sector_match_count__copy_")
        for name in names
    ) == 3
    assert sum(
        name == "disclosure_delay_days"
        or name.startswith("disclosure_delay_days__copy_")
        for name in names
    ) == 2
    assert sum(
        name == "ticker_prior_trades_1y"
        or name.startswith("ticker_prior_trades_1y__copy_")
        for name in names
    ) == 2


def test_combined_duplication_cyclical_month_replaces_month_one_hot():
    train, val, test = _splits()
    _, _, _, names = build_gnb_design_matrices(
        train, val, test, variant="log1p_dup_3_2_2_cyclical_month"
    )
    assert "filed_month_sin" in names
    assert "filed_month_cos" in names
    assert not any(
        name.startswith("filed_month_")
        and name not in {"filed_month_sin", "filed_month_cos"}
        for name in names
    )
    assert any(name.startswith("committee_sector_match_level") for name in names)
    assert sum(
        name == "committee_sector_match_count"
        or name.startswith("committee_sector_match_count__copy_")
        for name in names
    ) == 3


def test_unknown_variant_raises():
    train, val, test = _splits()
    with pytest.raises(ValueError):
        build_gnb_design_matrices(train, val, test, variant="nope")


def test_research_variant_is_an_available_candidate():
    assert GNB_RESEARCH_VARIANT == "log1p"
    assert GNB_RESEARCH_VARIANT in GNB_VARIANTS
