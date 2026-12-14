"""Feature definitions and the focused Shallow-MLP scaling configuration.

This module is the single place where the default feature set and the
post-standardization feature scaling for the focused Shallow MLP are defined.
Decisions behind the scaling values are documented in
the recorded experiment history.

Important: the scaling factors apply ONLY to the focused Shallow MLP design
matrix (``ml_core.design.build_focused_mlp_design_matrices``). Gaussian NB and
the other model families use the unscaled standardized matrix from
``ml_core.design.build_design_matrices``.
"""
from committee_sector_features import (  # noqa: F401  (re-exported)
    COMMITTEE_CATEGORICAL_COLS,
    COMMITTEE_FEATURE_COLS,
)
from vix_features import (  # noqa: F401  (re-exported)
    VIX_CATEGORICAL_COLS,
    VIX_NUMERIC_COLS,
)


# --- default feature set (all model families) -------------------------------

BASE_NUMERIC_COLS = [
    "disclosure_delay_days",
    "trade_size_mid_usd",
    "pre_5d_return",
    "pre_20d_return",
    "ticker_prior_trades_1y",
    "politician_prior_known_trades_disclosure",
    "politician_skill_score_disclosure",
    "politician_prior_known_trades_trade",
    "politician_skill_score_trade",
    "co_trade_count_5d_public_known",
    *COMMITTEE_FEATURE_COLS,
    *VIX_NUMERIC_COLS,
]

MOMENTUM_SEPARATE_COLS = [
    "excess_mom_5d",
    "excess_mom_20d",
    "excess_mom_60d",
    "excess_mom_120d",
]
MOMENTUM_SCORE_COLS = ["momentum_score"]

FEATURE_MODES = ("baseline", "separate_momentum", "momentum_score")

DEFAULT_CATEGORICAL_COLS = [
    "filed_month",
    *COMMITTEE_CATEGORICAL_COLS,
    *VIX_CATEGORICAL_COLS,
]


# --- focused Shallow MLP ------------------------------------------------------

# Column names that the scaling experiments refer to.
COMMITTEE_COL = "committee_sector_match_count"
DISCLOSURE_DELAY_COL = "disclosure_delay_days"
POLITICIAN_PRIOR_TRADES_TRADE_COL = "politician_prior_known_trades_trade"
TICKER_PRIOR_TRADES_COL = "ticker_prior_trades_1y"
ACTIVE_COMMITTEE_COL = "active_committee_count_trade_date"

# Current focused Shallow MLP scaling, applied after train-set
# standardization. Values were selected in the experiments logged on
# 2026-06-11 in the recorded experiment history. Features not listed here
# stay at 1x.
COMMITTEE_SCALE = 5.0
DISCLOSURE_DELAY_SCALE = 2.0
POLITICIAN_PRIOR_TRADES_TRADE_SCALE = 1.0
TICKER_PRIOR_TRADES_SCALE = 2.0

FOCUSED_MLP_FEATURE_SCALES: dict[str, float] = {
    COMMITTEE_COL: COMMITTEE_SCALE,
    DISCLOSURE_DELAY_COL: DISCLOSURE_DELAY_SCALE,
    POLITICIAN_PRIOR_TRADES_TRADE_COL: POLITICIAN_PRIOR_TRADES_TRADE_SCALE,
    TICKER_PRIOR_TRADES_COL: TICKER_PRIOR_TRADES_SCALE,
}

# Features removed from the focused MLP matrix (redundant with the scaled
# committee match count).
FOCUSED_MLP_REMOVED_COLS = {"has_committee_sector_match"}

# The four correlated politician score/count features; focused-MLP variant
# experiments toggle subsets of these.
POLITICIAN_PAIR_COLS = {
    "politician_skill_score_disclosure",
    "politician_skill_score_trade",
    "politician_prior_known_trades_disclosure",
    "politician_prior_known_trades_trade",
}


def focused_mlp_numeric_cols(politician_cols: list[str] | None = None) -> list[str]:
    """Numeric columns of the focused Shallow MLP design matrix.

    ``politician_cols`` selects which of the four politician score/count
    features are kept; the default keeps all four (the current configuration).
    """
    if politician_cols is None:
        politician_cols = sorted(POLITICIAN_PAIR_COLS)
    selected = set(politician_cols)
    remove = (POLITICIAN_PAIR_COLS - selected) | FOCUSED_MLP_REMOVED_COLS
    cols = [col for col in BASE_NUMERIC_COLS if col not in remove]
    if COMMITTEE_COL not in cols:
        cols.append(COMMITTEE_COL)
    cols.extend(MOMENTUM_SEPARATE_COLS)
    for col in politician_cols:
        if col not in cols:
            cols.append(col)
    return list(dict.fromkeys(cols))
