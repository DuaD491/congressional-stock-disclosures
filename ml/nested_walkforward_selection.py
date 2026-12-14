"""Retrospective nested rolling-origin CV model selection (outer years 2020-2025).

Model selection is nested inside each outer test year, using only data from
before that year. For each outer test year Y:

1. Build every feasible inner walk-forward fold: train through V-1, validate on
   V, for inner validation years V < Y. A fold is feasible only when at least
   ``--min-inner-train-years`` distinct earlier training years exist (default
   3), so the earliest folds with a thin training window are excluded. The
   outer test year Y is never touched during this phase.
2. Score every candidate setup on every inner validation fold.
3. Aggregate each candidate across its inner folds.
4. SELECT one setup by aggregated validation metrics only. The default
   objective is top-decile SPY-excess. ``--selection-objective auc`` instead
   selects by mean validation AUC and is used for the Logistic-specific
   broad-ranking experiment.
5. Refit ONLY the selected setup on all rows before Y and evaluate it on the
   unseen outer test year Y -- exactly one test scoring per year.

At least ``--min-inner-folds`` feasible inner folds are required (default 2);
outer years with fewer are skipped with a recorded reason. Unselected
candidates carry no outer-test metrics: the outer year is scored once per year,
for the winner only, after selection.

The candidates are complete model+matrix setups, not just model families: the
focused Shallow-MLP matrix is a different design matrix from the generic one
(reduced numeric column set, ``filed_month`` as the only categorical, optional
post-standardization feature scaling), so a model paired with each matrix is a
distinct pipeline.

  gaussian_nb            GaussianNB   on the generic matrix (separate momentum)
  gaussian_nb_log1p      GaussianNB   on the experimental log1p GNB matrix
  gnb_log1p_exact_size   GaussianNB   log1p + exact historical trade amounts
  gnb_log1p_sector_unknown GaussianNB log1p + explicit unknown-sector category
  gnb_log1p_both         GaussianNB   log1p + both feature corrections
  logistic_l2            LogisticReg  on the generic matrix (separate momentum)
  logistic_l2_tweaked_*  LogisticReg  on a tailored linear matrix, C in {0.1,1,10}
  extra_trees            ExtraTrees   on the generic matrix (separate momentum)
  xgboost                XGBoost      on the generic matrix (control)
  xgboost_tweaked        XGBoost      on the tweaked-tree matrix (native cats + zero-flags)
  hist_gb                HistGB       on the generic matrix (control)
  hist_gb_tweaked        HistGB       on the tweaked-tree matrix (native cats + zero-flags)
  shallow_mlp_unscaled   Shallow MLP  on the focused matrix, all feature scales = 1x
  shallow_mlp_focused    Shallow MLP  on the focused matrix, documented 5x/2x/2x scaling

Each model family is paired with BOTH its edited feature matrix and a generic
control, so "use the better feature set per model" is decided on inner
validation folds only -- never on the outer test years. Adding these candidates
does not by itself make any edited matrix a default; the selector adopts one per
outer year only if it wins on validation.

``gaussian_nb_log1p`` differs from ``gaussian_nb`` only in the design matrix
(the documented ``log1p`` GNB variant vs the generic matrix); the GaussianNB
estimator is identical, so the contrast isolates the feature transform. It is
included as the reported experimental transform and must be chosen by the
leakage-safe selector rather than by retrospective fixed-comparison means.

Selection (``select_index``) reads only aggregated validation fields, so
outer-test labels/returns cannot affect the choice;
``tests/test_nested_walkforward_selection.py`` proves this, that every inner
validation year is strictly before Y with sufficient training history, and that
the outer year is scored exactly once per year, after selection.

RETROSPECTIVE, NOT AN UNTOUCHED HOLDOUT. This protocol removes the per-year
model-family / scaling-variant selection leakage. It does NOT make the outer
years a clean out-of-sample test: candidate definitions and some feature
variants were developed after observing these years. Read the outer-test
numbers as a retrospective nested-selection check, not as untouched-holdout
performance.

This is a reporting/diagnostic experiment; it writes its own CSV/HTML and does
not overwrite any existing headline result (the corrected full multi-model
walk-forward outputs are produced separately and are not part of this script).
"""
import argparse
import html
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone

from ml_core.data_canon import (
    CANONICAL_ACTIVE_FEATURE_VARIANT,
    CANONICAL_SAME_CLOSE_TABLES,
    CANONICAL_VIX_TABLE,
    run_stamp,
    write_run_stamp,
)
from ml_core.active_feature_corrections import apply_active_feature_corrections
from ml_core.datasets import load_combined_events
from ml_core.design import build_design_matrices, build_focused_mlp_design_matrices
from ml_core.gnb_features import build_gnb_design_matrices
from ml_core.logistic_features import build_logistic_design_matrices
from ml_core.tree_features import build_tree_tweaked_frames
from ml_core.event_frame import add_derived_match_flags, apply_training_buckets
from ml_core.feature_config import FOCUSED_MLP_FEATURE_SCALES, focused_mlp_numeric_cols
from ml_core.metrics import evaluate
from ml_core.models import logistic_l2_model, model_specs, score_model, shallow_mlp_model


TARGET_COL = "label_excess_20d"
RETURN_COL = "excess_return_20d"

UNSCALED_MLP_SCALES = {col: 1.0 for col in FOCUSED_MLP_FEATURE_SCALES}

# Ordered list of candidate setups. Order is also the deterministic tie-break
# preference when validation metrics are exactly equal (earlier wins).
CANDIDATES = [
    {"setup": "gaussian_nb", "model_family": "gaussian_nb", "matrix": "generic", "scaling": "n/a"},
    {"setup": "gaussian_nb_log1p", "model_family": "gaussian_nb", "matrix": "log1p", "scaling": "n/a"},
    {
        "setup": "gnb_log1p_exact_size",
        "model_family": "gaussian_nb",
        "matrix": "log1p_exact_trade_size",
        "scaling": "n/a",
    },
    {
        "setup": "gnb_log1p_sector_unknown",
        "model_family": "gaussian_nb",
        "matrix": "log1p_sector_unknown",
        "scaling": "n/a",
    },
    {
        "setup": "gnb_log1p_both",
        "model_family": "gaussian_nb",
        "matrix": "log1p_exact_trade_size_sector_unknown",
        "scaling": "n/a",
    },
    {"setup": "logistic_l2", "model_family": "logistic_l2", "matrix": "generic", "scaling": "C=1.0"},
    # Tailored linear matrix with a small pre-registered regularization grid.
    # Each C value is a complete candidate and can win only on inner validation.
    {"setup": "logistic_l2_tweaked_c0_1", "model_family": "logistic_l2", "matrix": "logistic_tweaked", "scaling": "C=0.1"},
    {"setup": "logistic_l2_tweaked_c1", "model_family": "logistic_l2", "matrix": "logistic_tweaked", "scaling": "C=1.0"},
    {"setup": "logistic_l2_tweaked_c10", "model_family": "logistic_l2", "matrix": "logistic_tweaked", "scaling": "C=10.0"},
    {"setup": "extra_trees", "model_family": "extra_trees", "matrix": "generic", "scaling": "n/a"},
    # Tree families with their edited (tweaked) matrix vs the generic control.
    # The tweak (native categoricals + zero-flags + de-duped numerics) only
    # helps trees; the generic control lets the selector reject it if it does
    # not win on inner validation.
    {"setup": "xgboost", "model_family": "xgboost", "matrix": "generic", "scaling": "n/a"},
    {"setup": "xgboost_tweaked", "model_family": "xgboost", "matrix": "tree_tweaked", "scaling": "n/a"},
    {"setup": "hist_gb", "model_family": "hist_gradient_boosting", "matrix": "generic", "scaling": "n/a"},
    {"setup": "hist_gb_tweaked", "model_family": "hist_gradient_boosting", "matrix": "tree_tweaked", "scaling": "n/a"},
    {"setup": "shallow_mlp_unscaled", "model_family": "shallow_mlp", "matrix": "focused", "scaling": "unscaled"},
    {"setup": "shallow_mlp_focused", "model_family": "shallow_mlp", "matrix": "focused", "scaling": "focused_5x_2x_2x"},
]
# Setup -> model_specs family (also used to build the estimator).
_SETUP_FAMILY = {c["setup"]: c["model_family"] for c in CANDIDATES}
_TWEAKED_TREE = {"xgboost_tweaked", "hist_gb_tweaked"}
_TAILORED_LOGISTIC_C = {
    "logistic_l2_tweaked_c0_1": 0.1,
    "logistic_l2_tweaked_c1": 1.0,
    "logistic_l2_tweaked_c10": 10.0,
}
_ACTIVE_FEATURE_SETUP_VARIANT = {
    "gnb_log1p_exact_size": "exact_trade_size",
    "gnb_log1p_sector_unknown": "sector_unknown",
    "gnb_log1p_both": "exact_trade_size_sector_unknown",
}


MIN_INNER_FOLDS = 2
MIN_INNER_TRAIN_YEARS = 3


def candidate_group(name: str) -> list[dict[str, str]]:
    """Return a named candidate subset without mutating the registry."""
    if name == "all":
        return [dict(candidate) for candidate in CANDIDATES]
    if name == "logistic":
        return [
            dict(candidate)
            for candidate in CANDIDATES
            if candidate["model_family"] == "logistic_l2"
        ]
    if name == "active_feature_corrections":
        allowed = {
            "gaussian_nb_log1p",
            "gnb_log1p_exact_size",
            "gnb_log1p_sector_unknown",
            "gnb_log1p_both",
        }
        return [
            dict(candidate) for candidate in CANDIDATES if candidate["setup"] in allowed
        ]
    if name == "portfolio_core":
        # Small deterministic pool fixed before the honest portfolio run.
        # Retrospectively scaled MLP and experimental feature variants are
        # deliberately excluded.
        allowed = {
            "gaussian_nb",
            "gaussian_nb_log1p",
            "logistic_l2",
            "extra_trees",
        }
        return [
            dict(candidate) for candidate in CANDIDATES if candidate["setup"] in allowed
        ]
    raise ValueError(f"unknown candidate group: {name!r}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Retrospective nested rolling-origin CV model selection (2020-2025)."
    )
    parser.add_argument("--db-path", default="data/ptr.db")
    parser.add_argument(
        "--historical-table",
        default=CANONICAL_SAME_CLOSE_TABLES["historical"],
    )
    parser.add_argument(
        "--live-table",
        default=CANONICAL_SAME_CLOSE_TABLES["live"],
    )
    parser.add_argument("--vix-table", default=CANONICAL_VIX_TABLE)
    parser.add_argument(
        "--active-feature-variant",
        choices=(
            "control",
            "exact_trade_size",
            "sector_unknown",
            "exact_trade_size_sector_unknown",
        ),
        default=None,
        help=(
            "Base event-feature semantics. Defaults to control for the "
            "active-feature correction comparison and otherwise to the "
            "canonical corrected variant."
        ),
    )
    parser.add_argument("--start-test-year", type=int, default=2020)
    parser.add_argument("--end-test-year", type=int, default=2025)
    parser.add_argument("--min-inner-folds", type=int, default=MIN_INNER_FOLDS)
    parser.add_argument(
        "--min-inner-train-years",
        type=int,
        default=MIN_INNER_TRAIN_YEARS,
        help="An inner validation year V is feasible only with this many distinct earlier training years.",
    )
    parser.add_argument("--top-tickers", type=int, default=100)
    parser.add_argument("--top-names", type=int, default=50)
    parser.add_argument(
        "--candidate-group",
        choices=(
            "all",
            "logistic",
            "active_feature_corrections",
            "portfolio_core",
        ),
        default="all",
        help=(
            "Evaluate all registered setups, generic/tailored Logistic L2, or "
            "the fixed log1p-GNB active-feature correction candidates."
        ),
    )
    parser.add_argument(
        "--selection-objective",
        choices=("top_decile_excess", "auc"),
        default="top_decile_excess",
        help="Inner-validation objective used to choose the outer-year setup.",
    )
    parser.add_argument("--output-dir", default="ml/output/nested_walkforward_selection")
    # These default to None and are placed UNDER --output-dir (see main), so a
    # versioned run writes a self-contained directory and never clobbers the
    # committed headline reports. Pass an explicit path only to override one.
    parser.add_argument("--csv-output", default=None)
    parser.add_argument("--folds-csv-output", default=None)
    parser.add_argument("--summary-csv-output", default=None)
    parser.add_argument("--html-output", default=None)
    return parser


def _candidate_model(setup: str) -> object:
    family = _SETUP_FAMILY[setup]
    if setup in _TAILORED_LOGISTIC_C:
        return logistic_l2_model(c=_TAILORED_LOGISTIC_C[setup])
    if family == "shallow_mlp":
        return shallow_mlp_model()
    model = clone(dict(model_specs())[family])
    # Tweaked-tree candidates read native categorical columns from the frame.
    if setup == "xgboost_tweaked":
        model.set_params(enable_categorical=True)
    elif setup == "hist_gb_tweaked":
        model.set_params(categorical_features="from_dtype")
    return model


def _matrices(
    setup: str,
    fit_frame: pd.DataFrame,
    eval_frame: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Design matrices for one candidate: a fit matrix (from ``fit_frame``) and
    an eval matrix (from ``eval_frame``), standardized on the fit frame.

    The builders take three frames; the third only contributes train-stat
    standardization, so we pass ``eval_frame`` twice and discard the duplicate.
    No other frame is read, so an inner fold never touches the outer test year
    and an outer refit never touches anything after Y-1.
    """
    if setup in _TWEAKED_TREE:
        # Native-categorical tweaked-tree frames (pandas category dtype). Fit and
        # eval categories are fixed from the FIT frame, so an inner fold never
        # sees eval/outer categories. model.fit / score_model accept DataFrames.
        fit_df, eval_df, _test_df, names, _cats = build_tree_tweaked_frames(
            fit_frame, eval_frame, eval_frame
        )
        return fit_df, eval_df, len(names)

    if setup == "gaussian_nb_log1p" or setup in _ACTIVE_FEATURE_SETUP_VARIANT:
        # Research-default log1p GNB matrix (no intercept column; GNB-specific
        # log1p transform + train-aligned one-hot). Identical builder to the
        # GNB feature-variant experiment, so the matrix matches exactly.
        if setup in _ACTIVE_FEATURE_SETUP_VARIANT:
            correction = _ACTIVE_FEATURE_SETUP_VARIANT[setup]
            fit_frame = apply_active_feature_corrections(fit_frame, variant=correction)
            eval_frame = apply_active_feature_corrections(eval_frame, variant=correction)
        fit_x, eval_x, _dup, names = build_gnb_design_matrices(
            fit_frame, eval_frame, eval_frame, variant="log1p"
        )
        return fit_x, eval_x, len(names)

    if setup in _TAILORED_LOGISTIC_C:
        fit_x, eval_x, _dup, names = build_logistic_design_matrices(
            fit_frame, eval_frame, eval_frame
        )
        return fit_x, eval_x, len(names)

    if _SETUP_FAMILY[setup] == "shallow_mlp":
        scales = UNSCALED_MLP_SCALES if setup == "shallow_mlp_unscaled" else FOCUSED_MLP_FEATURE_SCALES
        fit_x, eval_x, _dup, names = build_focused_mlp_design_matrices(
            fit_frame, eval_frame, eval_frame, numeric_cols=focused_mlp_numeric_cols(), feature_scales=scales
        )
        return fit_x, eval_x, len(names)

    # Generic standardized + one-hot matrix (intercept stripped for sklearn):
    # gaussian_nb, extra_trees, logistic_l2, and the generic tree controls.
    fit_x, eval_x, _dup, names = build_design_matrices(
        fit_frame, eval_frame, eval_frame, feature_mode="separate_momentum"
    )
    return fit_x[:, 1:], eval_x[:, 1:], len(names) - 1


def fit_candidate_scores(
    setup: str,
    fit_frame: pd.DataFrame,
    eval_frame: pd.DataFrame,
) -> tuple[np.ndarray, dict[str, object], int]:
    """Fit one complete candidate and return scores, metrics, feature count."""
    fit_x, eval_x, feature_count = _matrices(setup, fit_frame, eval_frame)
    model = _candidate_model(setup)
    model.fit(fit_x, fit_frame[TARGET_COL].to_numpy(dtype=int))
    scores = score_model(model, eval_x)
    metrics = evaluate(eval_frame, scores, target_col=TARGET_COL, return_col=RETURN_COL)
    return scores, metrics, feature_count


def _fit_and_score(
    setup: str,
    fit_frame: pd.DataFrame,
    eval_frame: pd.DataFrame,
) -> tuple[dict[str, object], int]:
    """Compatibility wrapper returning metrics and feature count."""
    _scores, metrics, feature_count = fit_candidate_scores(
        setup, fit_frame, eval_frame
    )
    return metrics, feature_count


def _prepare(events: pd.DataFrame, fit_mask: pd.Series, eval_mask: pd.Series, *, top_tickers: int, top_names: int):
    """Materialize a (fit, eval) split with the shared feature-column defaults
    and derived committee-match flags. Returns ``None`` if either side is empty."""
    fit_frame = events[fit_mask].copy()
    eval_frame = events[eval_mask].copy()
    if fit_frame.empty or eval_frame.empty:
        return None
    fit_frame, eval_frame, _ = apply_training_buckets(
        fit_frame, eval_frame, eval_frame, top_tickers=top_tickers, top_names=top_names
    )
    return add_derived_match_flags(fit_frame), add_derived_match_flags(eval_frame)


def feasible_inner_validation_years(
    years_available,
    outer_year: int,
    *,
    min_train_years: int = MIN_INNER_TRAIN_YEARS,
) -> list[int]:
    """Inner validation years V for an outer test year Y.

    V is feasible only when it is an available year strictly before Y AND at
    least ``min_train_years`` distinct earlier training years (years < V) are
    available, so folds with a thin initial training window are excluded.
    """
    years = sorted({int(y) for y in years_available})
    available = set(years)
    feasible = []
    for v in years:
        if v >= outer_year:
            continue
        earlier_train_years = sum(1 for y in available if y < v)
        if earlier_train_years >= min_train_years:
            feasible.append(v)
    return feasible


def _rank_value(value: object) -> float:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return float("-inf")
    return float(value)


def _rank_lower_value(value: object) -> float:
    """Rank a lower-is-better metric while keeping missing values worst."""
    ranked = _rank_value(value)
    return float("-inf") if ranked == float("-inf") else -ranked


def aggregate_folds(fold_metrics: list[dict[str, object]]) -> dict[str, object]:
    """Aggregate one candidate's per-inner-fold validation metrics.

    Primary: mean top-decile SPY-excess. Also: positive-fold count/share, mean
    AUC (secondary), and the top-decile-excess standard deviation (stability).
    """
    excess = np.array(
        [m["mean_return_top_decile"] if m["mean_return_top_decile"] is not None else np.nan for m in fold_metrics],
        dtype=float,
    )
    auc = np.array(
        [m["auc"] if m["auc"] is not None else np.nan for m in fold_metrics],
        dtype=float,
    )
    n = len(fold_metrics)
    finite_excess = excess[~np.isnan(excess)]
    return {
        "n_inner_folds": int(n),
        "mean_val_top_decile_excess": float(np.nanmean(excess)) if finite_excess.size else float("nan"),
        "std_val_top_decile_excess": float(np.nanstd(excess, ddof=1)) if finite_excess.size >= 2 else float("nan"),
        "positive_val_folds": int((excess > 0).sum()),
        "positive_val_share": float((excess > 0).sum() / n) if n else float("nan"),
        "mean_val_auc": float(np.nanmean(auc)) if (~np.isnan(auc)).any() else float("nan"),
        "std_val_auc": float(np.nanstd(auc, ddof=1)) if (~np.isnan(auc)).sum() >= 2 else float("nan"),
    }


def select_index(
    candidates: list[dict[str, object]],
    *,
    objective: str = "top_decile_excess",
) -> int:
    """Select by aggregated validation fields only.

    The default objective uses mean top-decile excess, positive-fold share,
    lower excess dispersion, and AUC. The AUC objective uses mean AUC, lower
    AUC dispersion, then the economic validation metrics. Candidate order is
    the final deterministic tie-break. Outer-test outcomes are never read.
    """
    if not candidates:
        raise ValueError("no candidates to select from")
    if objective == "auc":
        return max(
            range(len(candidates)),
            key=lambda i: (
                _rank_value(candidates[i]["mean_val_auc"]),
                _rank_lower_value(candidates[i].get("std_val_auc")),
                _rank_value(candidates[i]["mean_val_top_decile_excess"]),
                _rank_value(candidates[i]["positive_val_share"]),
                -i,
            ),
        )
    if objective != "top_decile_excess":
        raise ValueError(f"unknown selection objective: {objective!r}")
    return max(
        range(len(candidates)),
        key=lambda i: (
            _rank_value(candidates[i]["mean_val_top_decile_excess"]),
            _rank_value(candidates[i]["positive_val_share"]),
            _rank_lower_value(candidates[i]["std_val_top_decile_excess"]),
            _rank_value(candidates[i]["mean_val_auc"]),
            -i,
        ),
    )


def run_outer_year(
    events: pd.DataFrame,
    outer_year: int,
    *,
    top_tickers: int,
    top_names: int,
    min_inner_folds: int = MIN_INNER_FOLDS,
    min_inner_train_years: int = MIN_INNER_TRAIN_YEARS,
    candidates: list[dict[str, str]] | None = None,
    selection_objective: str = "top_decile_excess",
) -> dict[str, object]:
    """Nested rolling-origin CV for one outer test year Y.

    Inner phase: for every feasible inner validation year V < Y (feasible =
    at least ``min_inner_train_years`` distinct earlier training years), build
    the fold (train through V-1, validate on V) and score every candidate --
    the outer test year Y is never touched. Selection aggregates each candidate
    across inner folds and picks by mean top-decile excess, positive-fold
    share, lower excess standard deviation, and mean AUC. Outer phase: refit
    ONLY the selected setup on all rows before Y and score test Y exactly once.
    Returns a dict with ``skipped``/``reason`` and the per-fold and
    per-candidate rows. Outer years with < ``min_inner_folds`` feasible inner
    folds are skipped.
    """
    pool = CANDIDATES if candidates is None else candidates
    if not pool:
        raise ValueError("candidate pool must not be empty")
    years = events["year"]
    train_window_rule = f">= {min_inner_train_years} earlier training years before each inner validation year"
    inner_years = feasible_inner_validation_years(
        years.unique(), outer_year, min_train_years=min_inner_train_years
    )
    if len(inner_years) < min_inner_folds:
        return {
            "skipped": True,
            "outer_year": int(outer_year),
            "reason": (
                f"{len(inner_years)} feasible inner validation year(s) "
                f"({inner_years}) with {train_window_rule}; need >= {min_inner_folds}"
            ),
            "fold_rows": [],
            "candidate_rows": [],
        }
    if events[years == outer_year].empty:
        return {
            "skipped": True,
            "outer_year": int(outer_year),
            "reason": f"no rows for outer test year {outer_year}",
            "fold_rows": [],
            "candidate_rows": [],
        }

    # --- inner phase: validation folds only (never touches outer year Y) ---
    fold_rows: list[dict[str, object]] = []
    per_candidate: dict[str, list[dict[str, object]]] = {c["setup"]: [] for c in pool}
    for validation_year in inner_years:
        split = _prepare(
            events, years <= validation_year - 1, years == validation_year,
            top_tickers=top_tickers, top_names=top_names,
        )
        if split is None:
            continue
        inner_train, inner_val = split
        inner_val.attrs["split"] = "inner_validation"
        train_year_min = int(inner_train["year"].min())
        train_year_max = int(inner_train["year"].max())
        for candidate in pool:
            metrics, feature_count = _fit_and_score(candidate["setup"], inner_train, inner_val)
            per_candidate[candidate["setup"]].append(metrics)
            fold_rows.append(
                {
                    "outer_test_year": int(outer_year),
                    "selection_objective": selection_objective,
                    **candidate,
                    "inner_train_years": f"{train_year_min}-{train_year_max}",
                    "inner_train_year_min": train_year_min,
                    "inner_train_year_max": train_year_max,
                    "inner_train_year_count": int(inner_train["year"].nunique()),
                    "inner_validation_year": int(validation_year),
                    "inner_train_rows": int(len(inner_train)),
                    "inner_validation_rows": int(len(inner_val)),
                    "feature_count": int(feature_count),
                    "val_top_decile_excess": metrics["mean_return_top_decile"],
                    "val_auc": metrics["auc"],
                    "val_precision_top_decile": metrics["precision_top_decile"],
                }
            )

    # --- selection: aggregated validation metrics only ---
    candidate_rows: list[dict[str, object]] = []
    for candidate in pool:
        agg = aggregate_folds(per_candidate[candidate["setup"]])
        candidate_rows.append(
            {
                "outer_test_year": int(outer_year),
                "selection_objective": selection_objective,
                "inner_validation_years": ",".join(str(v) for v in inner_years),
                "inner_train_window_rule": train_window_rule,
                **candidate,
                **agg,
                "selected": False,
                "refit_on": "",
                "test_rows": int(len(events[years == outer_year])),
                "test_auc": np.nan,
                "test_precision_top_decile": np.nan,
                "test_top_decile_excess": np.nan,
            }
        )
    chosen = select_index(candidate_rows, objective=selection_objective)
    candidate_rows[chosen]["selected"] = True

    # --- outer phase: score ONLY the selected setup on Y, exactly once ---
    setup = str(candidate_rows[chosen]["setup"])
    outer_split = _prepare(
        events, years < outer_year, years == outer_year,
        top_tickers=top_tickers, top_names=top_names,
    )
    candidate_rows[chosen]["refit_on"] = "all rows before Y (<= Y-1)"
    if outer_split is None:
        raise RuntimeError(f"outer split unexpectedly empty for test year {outer_year}")
    fit_frame, test_frame = outer_split
    test_frame.attrs["split"] = "outer_test"
    test_metrics, _ = _fit_and_score(setup, fit_frame, test_frame)
    candidate_rows[chosen]["test_auc"] = test_metrics["auc"]
    candidate_rows[chosen]["test_precision_top_decile"] = test_metrics["precision_top_decile"]
    candidate_rows[chosen]["test_top_decile_excess"] = test_metrics["mean_return_top_decile"]

    return {
        "skipped": False,
        "outer_year": int(outer_year),
        "reason": None,
        "fold_rows": fold_rows,
        "candidate_rows": candidate_rows,
    }


def run_nested_cv(
    events: pd.DataFrame,
    *,
    start_test_year: int,
    end_test_year: int,
    top_tickers: int,
    top_names: int,
    min_inner_folds: int = MIN_INNER_FOLDS,
    min_inner_train_years: int = MIN_INNER_TRAIN_YEARS,
    candidates: list[dict[str, str]] | None = None,
    selection_objective: str = "top_decile_excess",
) -> tuple[pd.DataFrame, pd.DataFrame, dict[int, str], list[dict[str, object]]]:
    """Run nested rolling-origin CV for each outer year. Returns
    (candidate_results, fold_results, selected, skipped)."""
    candidate_rows: list[dict[str, object]] = []
    fold_rows: list[dict[str, object]] = []
    selected: dict[int, str] = {}
    skipped: list[dict[str, object]] = []
    for outer_year in range(start_test_year, end_test_year + 1):
        result = run_outer_year(
            events, outer_year,
            top_tickers=top_tickers, top_names=top_names,
            min_inner_folds=min_inner_folds,
            min_inner_train_years=min_inner_train_years,
            candidates=candidates,
            selection_objective=selection_objective,
        )
        if result["skipped"]:
            skipped.append({"outer_test_year": result["outer_year"], "reason": result["reason"]})
            continue
        fold_rows.extend(result["fold_rows"])
        candidate_rows.extend(result["candidate_rows"])
        chosen = next(row for row in result["candidate_rows"] if row["selected"])
        selected[result["outer_year"]] = str(chosen["setup"])
    if not candidate_rows:
        raise SystemExit(
            "No outer years produced results (all skipped for too few inner folds)."
        )
    return pd.DataFrame(candidate_rows), pd.DataFrame(fold_rows), selected, skipped


def _fmt(value: object, *, pct: bool = False) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    if pct:
        return f"{float(value) * 100:.2f}%"
    return f"{float(value):.4f}"


def write_html(
    results: pd.DataFrame,
    folds: pd.DataFrame,
    selected: dict[int, str],
    skipped: list[dict[str, object]],
    path: Path,
) -> None:
    years = sorted(int(y) for y in results["outer_test_year"].unique())
    refit_text = "refit on all rows before Y (&le; Y-1)"
    train_window_rule = (
        str(results["inner_train_window_rule"].iloc[0])
        if "inner_train_window_rule" in results.columns and not results.empty
        else "minimum initial training window"
    )
    selection_objective = str(results["selection_objective"].iloc[0])
    input_text = ""
    if {"historical_table", "live_table", "vix_table"} <= set(results.columns):
        input_text = (
            f" Inputs: {html.escape(str(results['historical_table'].iloc[0]))} + "
            f"{html.escape(str(results['live_table'].iloc[0]))}; VIX: "
            f"{html.escape(str(results['vix_table'].iloc[0]))}."
        )

    summary_rows = []
    for year in years:
        row = results[(results["outer_test_year"] == year) & results["selected"]].iloc[0]
        summary_rows.append(
            "<tr>"
            f"<td class='num'>{year}</td>"
            f"<td class='num'>{int(row['n_inner_folds'])}</td>"
            f"<td>{html.escape(str(row['inner_validation_years']))}</td>"
            f"<td><b>{html.escape(str(row['setup']))}</b></td>"
            f"<td class='num'>{_fmt(row['mean_val_top_decile_excess'], pct=True)}</td>"
            f"<td class='num'>{int(row['positive_val_folds'])}/{int(row['n_inner_folds'])}</td>"
            f"<td class='num'>{_fmt(row['mean_val_auc'])}</td>"
            f"<td class='num sep'>{_fmt(row['test_auc'])}</td>"
            f"<td class='num'>{_fmt(row['test_precision_top_decile'])}</td>"
            f"<td class='num'>{_fmt(row['test_top_decile_excess'], pct=True)}</td>"
            "</tr>"
        )

    agg_rows = []
    for year in years:
        subset = results[results["outer_test_year"] == year]
        head = subset.iloc[0]
        agg_rows.append(
            f"<tr class='year-row'><th colspan='10'>Outer test year {year}: inner validation folds on "
            f"{html.escape(str(head['inner_validation_years']))} "
            f"(test rows {int(head['test_rows'])}); selected setup {refit_text}</th></tr>"
        )
        for row in subset.itertuples(index=False):
            cls = "selected" if row.selected else ""
            mark = "&#10003; " if row.selected else ""
            agg_rows.append(
                f"<tr class='{cls}'>"
                f"<td>{mark}{html.escape(str(row.setup))}</td>"
                f"<td>{html.escape(str(row.scaling))}</td>"
                f"<td class='num'>{int(row.n_inner_folds)}</td>"
                f"<td class='num'>{_fmt(row.mean_val_top_decile_excess, pct=True)}</td>"
                f"<td class='num'>{_fmt(row.std_val_top_decile_excess, pct=True)}</td>"
                f"<td class='num'>{int(row.positive_val_folds)}/{int(row.n_inner_folds)}</td>"
                f"<td class='num'>{_fmt(row.mean_val_auc)}</td>"
                f"<td class='num sep'>{_fmt(row.test_auc)}</td>"
                f"<td class='num'>{_fmt(row.test_precision_top_decile)}</td>"
                f"<td class='num'>{_fmt(row.test_top_decile_excess, pct=True)}</td>"
                "</tr>"
            )

    fold_rows = []
    for year in years:
        subset = folds[folds["outer_test_year"] == year]
        for v in sorted(subset["inner_validation_year"].unique()):
            fold = subset[subset["inner_validation_year"] == v]
            head = fold.iloc[0]
            fold_rows.append(
                f"<tr class='year-row'><th colspan='6'>Outer {year} &mdash; inner fold: train "
                f"{html.escape(str(head['inner_train_years']))} &rarr; validate {int(v)} "
                f"(train {int(head['inner_train_rows'])} / val {int(head['inner_validation_rows'])} rows)</th></tr>"
            )
            for row in fold.itertuples(index=False):
                fold_rows.append(
                    "<tr>"
                    f"<td>{html.escape(str(row.setup))}</td>"
                    f"<td>{html.escape(str(row.scaling))}</td>"
                    f"<td class='num'>{int(row.inner_train_year_min)}-{int(row.inner_train_year_max)}</td>"
                    f"<td class='num'>{int(row.inner_validation_year)}</td>"
                    f"<td class='num'>{_fmt(row.val_top_decile_excess, pct=True)}</td>"
                    f"<td class='num'>{_fmt(row.val_auc)}</td>"
                    "</tr>"
                )

    skipped_section = ""
    if skipped:
        skipped_lines = "".join(
            f"<li>Outer year {html.escape(str(s['outer_test_year']))}: {html.escape(str(s['reason']))}</li>"
            for s in skipped
        )
        skipped_section = (
            "<h2>Skipped outer years</h2>"
            f"<ul class='skip'>{skipped_lines}</ul>"
        )

    document = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Nested Rolling-Origin CV Model Selection</title>
<style>
:root{{--bg:#f5f6f8;--paper:#fff;--ink:#17212b;--muted:#5c6f82;--line:#d8dee6;--head:#e9edf2;
--sel:#dff0e8;--sel-ink:#11583f}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--ink);font-family:Aptos,"Segoe UI",Arial,sans-serif;line-height:1.45}}
main{{max-width:1200px;margin:0 auto;padding:32px 24px 56px}}h1{{margin:0 0 8px;font-size:28px}}h2{{font-size:18px;margin:26px 0 8px}}
p{{color:var(--muted);max-width:960px}}
table{{width:100%;border-collapse:collapse;background:var(--paper);border:1px solid var(--line);border-radius:8px;overflow:hidden;font-size:13px;margin-bottom:8px}}
th,td{{padding:8px 9px;border-bottom:1px solid var(--line);text-align:left;white-space:nowrap}}
th{{background:var(--head);font-weight:800}}.num{{text-align:right;font-variant-numeric:tabular-nums}}
.sep{{border-left:2px solid var(--line)}}
.year-row th{{background:#eef2f6;text-align:left}}
tr.selected td{{background:var(--sel)}}tr.selected td:first-child{{color:var(--sel-ink);font-weight:800}}
.warn{{background:#fdf3df;border:1px solid #e7d4a0;border-left:4px solid #8a6516;border-radius:8px;padding:12px 14px;margin:14px 0;color:#5c4a18;max-width:960px}}
.skip{{color:var(--muted)}}
</style></head><body><main>
<h1>Retrospective Nested Rolling-Origin CV Model Selection</h1>
<p>Each candidate is a complete model+matrix setup. For each outer test year Y,
model selection uses only years before Y. Objective:
<b>{html.escape(selection_objective)}</b>. Every feasible inner walk-forward
fold trains through V-1 and validates on V, where V &lt; Y. The winner is
selected without reading outer-test outcomes, then {refit_text} and scored
exactly once on Y. Unselected setups are never scored on the outer test year.
Initial training-window rule: {html.escape(train_window_rule)}. At least two
feasible validation years are required.{input_text}</p>
<div class="warn"><b>Retrospective, not an untouched holdout.</b> This nested protocol removes per-year
model and scaling selection leakage, but candidate definitions and some feature variants were developed
after observing these outer years. Read the numbers as a retrospective nested selection check, not
untouched holdout performance.</div>
<h2>Selected setup per outer year (validation choice &rarr; unseen test)</h2>
<table><thead><tr>
<th class='num'>Outer year</th><th class='num'>Inner folds</th><th>Inner val years</th><th>Selected setup</th>
<th class='num'>Mean val top-decile excess</th><th class='num'>Positive folds</th><th class='num'>Mean val AUC</th>
<th class='num sep'>Test AUC</th><th class='num'>Test top-decile precision</th><th class='num'>Test top-decile excess</th>
</tr></thead><tbody>{''.join(summary_rows)}</tbody></table>
{skipped_section}
<h2>Aggregated candidate metrics per outer year</h2>
<table><thead><tr>
<th>Setup</th><th>Scaling</th><th class='num'>Inner folds</th>
<th class='num'>Mean val top-decile excess</th><th class='num'>Std</th><th class='num'>Positive folds</th><th class='num'>Mean val AUC</th>
<th class='num sep'>Test AUC</th><th class='num'>Test top-decile precision</th><th class='num'>Test top-decile excess</th>
</tr></thead><tbody>{''.join(agg_rows)}</tbody></table>
<h2>Inner fold detail (train &rarr; validation years)</h2>
<table><thead><tr>
<th>Setup</th><th>Scaling</th><th class='num'>Train years</th><th class='num'>Validation year</th>
<th class='num'>Val top-decile excess</th><th class='num'>Val AUC</th>
</tr></thead><tbody>{''.join(fold_rows)}</tbody></table>
</main></body></html>"""
    path.write_text(document, encoding="utf-8")


def main() -> None:
    args = build_parser().parse_args()
    if args.active_feature_variant is None:
        args.active_feature_variant = (
            "control"
            if args.candidate_group == "active_feature_corrections"
            else CANONICAL_ACTIVE_FEATURE_VARIANT
        )
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    # Default every output under --output-dir so runs are self-contained and
    # never overwrite the committed headline reports; explicit paths still win.
    if args.csv_output is None:
        args.csv_output = str(output_dir / "ml_nested_walkforward_selection.csv")
    if args.folds_csv_output is None:
        args.folds_csv_output = str(output_dir / "ml_nested_walkforward_selection_folds.csv")
    if args.summary_csv_output is None:
        args.summary_csv_output = str(output_dir / "ml_nested_walkforward_selection_selected.csv")
    if args.html_output is None:
        args.html_output = str(output_dir / "ml_nested_walkforward_selection.html")
    for out in (args.csv_output, args.folds_csv_output, args.summary_csv_output, args.html_output):
        Path(out).parent.mkdir(parents=True, exist_ok=True)

    events = load_combined_events(args)
    pool = candidate_group(args.candidate_group)
    results, folds, selected, skipped = run_nested_cv(
        events,
        start_test_year=args.start_test_year,
        end_test_year=args.end_test_year,
        top_tickers=args.top_tickers,
        top_names=args.top_names,
        min_inner_folds=args.min_inner_folds,
        min_inner_train_years=args.min_inner_train_years,
        candidates=pool,
        selection_objective=args.selection_objective,
    )

    for frame in (results, folds):
        frame["historical_table"] = args.historical_table
        frame["live_table"] = args.live_table
        frame["vix_table"] = args.vix_table

    results.to_csv(args.csv_output, index=False)
    folds.to_csv(args.folds_csv_output, index=False)
    results[results["selected"]].to_csv(args.summary_csv_output, index=False)
    write_html(results, folds, selected, skipped, Path(args.html_output))
    stamp = run_stamp(
        tables={
            "historical": args.historical_table,
            "live": args.live_table,
            "vix": args.vix_table,
        },
        db_path=args.db_path,
        extra={
            "candidate_group": args.candidate_group,
            "active_feature_variant": args.active_feature_variant,
            "selection_objective": args.selection_objective,
            "start_test_year": int(args.start_test_year),
            "end_test_year": int(args.end_test_year),
        },
    )
    write_run_stamp(output_dir / "run_config.json", stamp)
    (output_dir / "nested_walkforward_selection.json").write_text(
        json.dumps(
            {
                "selected_by_year": {str(year): setup for year, setup in selected.items()},
                "skipped": skipped,
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )

    print(
        json.dumps(
            {
                "selected_by_year": {str(year): setup for year, setup in selected.items()},
                "skipped_outer_years": skipped,
                "min_inner_folds": int(args.min_inner_folds),
                "min_inner_train_years": int(args.min_inner_train_years),
                "candidate_group": args.candidate_group,
                "selection_objective": args.selection_objective,
                "historical_table": args.historical_table,
                "live_table": args.live_table,
                "vix_table": args.vix_table,
                "selected_setup_refit_on": "all rows before Y (<= Y-1)",
                "evaluation": (
                    f"retrospective nested rolling-origin CV over "
                    f"{args.start_test_year}-{args.end_test_year}; candidate definitions "
                    "and some feature variants were developed after observing these years"
                ),
                "csv": args.csv_output,
                "folds_csv": args.folds_csv_output,
                "summary_csv": args.summary_csv_output,
                "html": args.html_output,
                "candidate_rows": int(len(results)),
                "fold_rows": int(len(folds)),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
