"""Tests for nested rolling-origin cross-validation model selection.

Core guarantees proven here:
  - selection reads only aggregated validation metrics (unit-level);
  - changing outer-test labels/returns cannot change any inner-fold metric or
    the selection (end-to-end);
  - every inner validation year is strictly before the outer test year;
  - inner training years always precede their validation year;
  - the outer test year is scored exactly once, after selection;
  - unselected candidates carry no outer-test metrics;
  - outer years with fewer than two feasible inner folds are skipped.
"""
import numpy as np
import pandas as pd
import pytest

from ml_core.data_canon import CANONICAL_SAME_CLOSE_TABLES, CANONICAL_VIX_TABLE
from ml_core.gnb_features import GNB_LOG1P_COLS
from nested_walkforward_selection import (
    CANDIDATES,
    aggregate_folds,
    build_parser,
    candidate_group,
    feasible_inner_validation_years,
    run_nested_cv,
    run_outer_year,
    select_index,
)


def test_parser_defaults_to_canonical_inputs():
    args = build_parser().parse_args([])
    assert args.historical_table == CANONICAL_SAME_CLOSE_TABLES["historical"]
    assert args.live_table == CANONICAL_SAME_CLOSE_TABLES["live"]
    assert args.vix_table == CANONICAL_VIX_TABLE
    assert (args.start_test_year, args.end_test_year) == (2020, 2025)


def test_active_feature_candidate_group_is_fixed_and_complete():
    setups = [row["setup"] for row in candidate_group("active_feature_corrections")]
    assert setups == [
        "gaussian_nb_log1p",
        "gnb_log1p_exact_size",
        "gnb_log1p_sector_unknown",
        "gnb_log1p_both",
    ]


def test_portfolio_core_excludes_retrospective_scaled_candidates():
    setups = [row["setup"] for row in candidate_group("portfolio_core")]
    assert setups == [
        "gaussian_nb",
        "gaussian_nb_log1p",
        "logistic_l2",
        "extra_trees",
    ]


# --- unit: selection ignores test fields, reads aggregated validation -------

def _cand(
    setup,
    mean_excess,
    mean_auc,
    *,
    positive_share=0.5,
    excess_std=0.02,
    test_excess=0.0,
    test_auc=0.0,
):
    return {
        "setup": setup,
        "mean_val_top_decile_excess": mean_excess,
        "positive_val_share": positive_share,
        "std_val_top_decile_excess": excess_std,
        "mean_val_auc": mean_auc,
        "test_top_decile_excess": test_excess,
        "test_auc": test_auc,
    }


def test_select_index_uses_mean_validation_top_decile_excess():
    cands = [
        _cand("a", 0.01, 0.55, test_excess=0.99, test_auc=0.99),
        _cand("b", 0.03, 0.50, test_excess=-0.99, test_auc=0.10),  # best mean val excess
        _cand("c", 0.02, 0.99, test_excess=0.99, test_auc=0.99),
    ]
    assert select_index(cands) == 1


def test_select_index_tie_breaks_on_positive_validation_share():
    cands = [
        _cand("a", 0.02, 0.60, positive_share=0.4),
        _cand("b", 0.02, 0.51, positive_share=0.8),
    ]
    assert select_index(cands) == 1


def test_select_index_then_prefers_lower_validation_excess_std():
    cands = [
        _cand("a", 0.02, 0.60, positive_share=0.8, excess_std=0.04),
        _cand("b", 0.02, 0.51, positive_share=0.8, excess_std=0.01),
    ]
    assert select_index(cands) == 1


def test_select_index_then_tie_breaks_on_mean_validation_auc():
    cands = [
        _cand("a", 0.02, 0.51, positive_share=0.8, excess_std=0.01),
        _cand("b", 0.02, 0.60, positive_share=0.8, excess_std=0.01),
    ]
    assert select_index(cands) == 1


def test_select_index_order_tiebreak_when_validation_equal():
    cands = [_cand("a", 0.02, 0.55, test_excess=0.0), _cand("b", 0.02, 0.55, test_excess=9.9)]
    assert select_index(cands) == 0


def test_select_index_handles_none_validation_metrics():
    cands = [_cand("a", None, None, test_excess=0.99), _cand("b", 0.01, 0.50)]
    assert select_index(cands) == 1


def test_select_index_treats_missing_stability_as_worst():
    cands = [
        _cand("a", 0.02, 0.60, positive_share=0.8, excess_std=None),
        _cand("b", 0.02, 0.51, positive_share=0.8, excess_std=0.03),
    ]
    assert select_index(cands) == 1


def test_select_index_invariant_to_arbitrary_test_fields():
    rng = np.random.default_rng(0)
    base = [
        _cand("gaussian_nb", 0.012, 0.52),
        _cand("extra_trees", 0.031, 0.49),
        _cand("shallow_mlp_unscaled", 0.020, 0.55),
        _cand("shallow_mlp_focused", 0.028, 0.58),
    ]
    chosen = select_index(base)
    for _ in range(50):
        perturbed = [dict(c) for c in base]
        for c in perturbed:
            c["test_top_decile_excess"] = float(rng.normal(0, 5))
            c["test_auc"] = float(rng.uniform(0, 1))
        assert select_index(perturbed) == chosen


def test_auc_objective_selects_by_validation_auc_only():
    cands = [
        {
            **_cand("a", 0.05, 0.52, test_auc=0.99),
            "std_val_auc": 0.01,
        },
        {
            **_cand("b", 0.01, 0.58, test_auc=0.01),
            "std_val_auc": 0.03,
        },
    ]
    assert select_index(cands, objective="auc") == 1
    cands[0]["test_auc"], cands[1]["test_auc"] = -10.0, 10.0
    assert select_index(cands, objective="auc") == 1


def test_logistic_candidate_group_contains_control_and_tweaked_grid_only():
    pool = candidate_group("logistic")
    assert {candidate["setup"] for candidate in pool} == {
        "logistic_l2",
        "logistic_l2_tweaked_c0_1",
        "logistic_l2_tweaked_c1",
        "logistic_l2_tweaked_c10",
    }
    assert all(candidate["model_family"] == "logistic_l2" for candidate in pool)


# --- unit: log1p GNB candidate wiring ---------------------------------------

def test_gaussian_nb_log1p_candidate_uses_log1p_matrix_and_gnb_model():
    """The log1p GNB candidate is wired to the research-default ``log1p`` matrix
    (genuinely different from the baseline ``gaussian_nb`` generic matrix) and to
    a GaussianNB estimator, so the contrast isolates the feature transform."""
    from sklearn.naive_bayes import GaussianNB

    import nested_walkforward_selection as nws

    assert "gaussian_nb_log1p" in {c["setup"] for c in CANDIDATES}

    # Same estimator family as baseline GNB, but distinct clones.
    base_model = nws._candidate_model("gaussian_nb")
    log1p_model = nws._candidate_model("gaussian_nb_log1p")
    assert isinstance(base_model, GaussianNB) and isinstance(log1p_model, GaussianNB)
    assert base_model is not log1p_model

    # Prepare a fit/eval split exactly as the selector does.
    events = _synthetic_events()
    prepared = nws._prepare(
        events, events["year"] <= 2020, events["year"] == 2021, top_tickers=100, top_names=50
    )
    assert prepared is not None
    fit_frame, eval_frame = prepared

    base_fit, _base_eval, _bn = nws._matrices("gaussian_nb", fit_frame, eval_frame)
    log1p_fit, log1p_eval, _ln = nws._matrices("gaussian_nb_log1p", fit_frame, eval_frame)

    # Same rows; a genuinely different design matrix (not a copy of baseline).
    assert log1p_fit.shape[0] == base_fit.shape[0]
    assert log1p_eval.shape[0] == eval_frame.shape[0]
    same = base_fit.shape == log1p_fit.shape and np.allclose(base_fit, log1p_fit)
    assert not same, "log1p GNB matrix must differ from the generic GNB matrix"


# --- unit: feasible inner fold construction ---------------------------------

def test_feasible_inner_validation_years_requires_min_training_years():
    avail = [2016, 2017, 2018, 2019, 2020, 2021, 2022]
    # Default rule: >= 3 distinct earlier training years.
    assert feasible_inner_validation_years(avail, 2022) == [2019, 2020, 2021]
    # 2017 (1 earlier year) and 2018 (2 earlier years) lack enough history.
    feasible = feasible_inner_validation_years(avail, 2022)
    assert 2017 not in feasible and 2018 not in feasible
    # Relaxing the rule admits earlier years; tightening removes them.
    assert feasible_inner_validation_years(avail, 2022, min_train_years=1) == [2017, 2018, 2019, 2020, 2021]
    assert feasible_inner_validation_years(avail, 2022, min_train_years=5) == [2021]
    assert feasible_inner_validation_years([], 2022) == []


def test_feasible_excludes_folds_with_too_little_history_end_to_end():
    events = _synthetic_events()  # years 2016-2022
    result = _run_outer(events, 2022)
    folds = pd.DataFrame(result["fold_rows"])
    # Only validation years with >= 3 earlier training years survive.
    assert sorted(folds["inner_validation_year"].unique()) == [2019, 2020, 2021]
    assert 2017 not in set(folds["inner_validation_year"])
    assert 2018 not in set(folds["inner_validation_year"])
    # Every realized fold actually has at least three distinct training years.
    assert (folds["inner_train_year_count"] >= 3).all()


def test_aggregate_folds_reports_stability_and_positive_share():
    folds = [
        {"mean_return_top_decile": 0.02, "auc": 0.55},
        {"mean_return_top_decile": -0.01, "auc": 0.48},
        {"mean_return_top_decile": 0.04, "auc": None},
    ]
    agg = aggregate_folds(folds)
    assert agg["n_inner_folds"] == 3
    assert agg["positive_val_folds"] == 2
    assert agg["positive_val_share"] == pytest.approx(2 / 3)
    assert agg["mean_val_top_decile_excess"] == pytest.approx((0.02 - 0.01 + 0.04) / 3)
    assert agg["mean_val_auc"] == pytest.approx((0.55 + 0.48) / 2)  # None ignored
    assert agg["std_val_top_decile_excess"] == pytest.approx(np.std([0.02, -0.01, 0.04], ddof=1))


# --- synthetic data ----------------------------------------------------------

FEATURE_NUMERIC = [
    "disclosure_delay_days", "trade_size_mid_usd", "pre_5d_return", "pre_20d_return",
    "ticker_prior_trades_1y", "politician_prior_known_trades_disclosure",
    "politician_skill_score_disclosure", "politician_prior_known_trades_trade",
    "politician_skill_score_trade", "co_trade_count_5d_public_known",
    "active_committee_count_trade_date", "committee_sector_match_count",
    "has_committee_sector_match", "vix_trade_level", "vix_trade_pre_5d_change",
    "vix_trade_pre_20d_change", "vix_disclosure_level",
    "excess_mom_5d", "excess_mom_20d", "excess_mom_60d", "excess_mom_120d", "momentum_score",
]

STRUCTURAL_CANDIDATES = [
    dict(candidate)
    for candidate in CANDIDATES
    if candidate["setup"] in {"gaussian_nb", "gaussian_nb_log1p"}
]


def _synthetic_events(seed: int = 7, years=(2016, 2017, 2018, 2019, 2020, 2021, 2022)) -> pd.DataFrame:
    """Combined-style frame with all feature columns and a learnable signal, so
    the four candidates fit and inner-fold validation metrics are well defined.

    Spans seven years so that, with the default 3 earlier-training-years rule,
    outer year 2022 has feasible inner validation years 2019/2020/2021."""
    rng = np.random.default_rng(seed)
    frames = []
    pid = 0
    for year in years:
        n = 80
        idx = np.arange(n)
        filed = pd.Timestamp(f"{year}-01-05") + pd.to_timedelta(rng.integers(0, 330, n), unit="D")
        data = {
            "source_purchase_id": pid + idx,
            "name": [f"P{i % 40}" for i in idx],
            "ticker_normalized": [f"T{i % 25}" for i in idx],
            "filed_date": filed,
            "traded_date": filed - pd.Timedelta(days=10),
            "exit_date": filed + pd.Timedelta(days=30),
            "chamber": "House",
            "committee_sector_match_level": rng.choice(["none", "partial", "strong"], n),
            "security_yahoo_sector": rng.choice(["Technology", "Financial Services", None], n),
            "trade_size_usd": "$1,001 - $15,000",
            "row_source": "historical" if year <= 2023 else "live_pipeline",
        }
        for col in FEATURE_NUMERIC:
            data[col] = rng.normal(0, 1, n)
        # Size/count/delay features are semantically non-negative (and the GNB
        # log1p matrix enforces it), so fold them to non-negative magnitudes.
        for col in GNB_LOG1P_COLS:
            data[col] = np.abs(data[col])
        signal = data["committee_sector_match_count"] + 0.5 * data["pre_5d_return"]
        prob = 1.0 / (1.0 + np.exp(-signal))
        label = (rng.uniform(0, 1, n) < prob).astype(int)
        data["label_excess_20d"] = label
        data["excess_return_20d"] = signal * 0.01 + rng.normal(0, 0.02, n)
        data["forward_return_20d"] = data["excess_return_20d"] + 0.01
        data["label_return_20d"] = (data["forward_return_20d"] > 0).astype(int)
        frames.append(pd.DataFrame(data))
        pid += n
    events = pd.concat(frames, ignore_index=True)
    events["filed_date"] = pd.to_datetime(events["filed_date"])
    events["year"] = events["filed_date"].dt.year
    return events


def test_active_feature_correction_candidate_builds_distinct_log1p_matrix():
    import nested_walkforward_selection as nws

    events = _synthetic_events()
    # Create exact-amount rows that the control leaves imputed and the
    # correction retains, plus sector-unknown rows.
    events.loc[events.index[:8], "trade_size_usd"] = "$231.65"
    events.loc[events.index[:8], "trade_size_mid_usd"] = np.nan
    events.loc[events.index[8:16], "security_yahoo_sector"] = None
    prepared = nws._prepare(
        events,
        events["year"] <= 2020,
        events["year"] == 2021,
        top_tickers=100,
        top_names=50,
    )
    assert prepared is not None
    fit, validation = prepared
    control_x, _control_val, _ = nws._matrices(
        "gaussian_nb_log1p", fit, validation
    )
    corrected_x, corrected_val, _ = nws._matrices(
        "gnb_log1p_both", fit, validation
    )
    assert corrected_x.shape[0] == control_x.shape[0]
    assert corrected_x.shape[1] >= control_x.shape[1]
    assert corrected_val.shape[0] == len(validation)
    assert (
        corrected_x.shape != control_x.shape
        or not np.allclose(control_x, corrected_x)
    )


def _run_outer(events, year, **kw):
    kw.setdefault("candidates", STRUCTURAL_CANDIDATES)
    return run_outer_year(events, year, top_tickers=100, top_names=50, **kw)


# --- end-to-end leakage and structural guarantees ---------------------------

def test_corrupting_outer_test_changes_neither_folds_nor_selection():
    events = _synthetic_events()
    year = 2022  # inner folds validate on 2019/2020/2021; outer test 2022

    base = _run_outer(events, year)
    assert not base["skipped"]
    base_folds = pd.DataFrame(base["fold_rows"]).set_index(["setup", "inner_validation_year"]).sort_index()
    base_cands = pd.DataFrame(base["candidate_rows"]).set_index("setup").sort_index()

    corrupted = events.copy()
    test_mask = corrupted["year"] == year
    assert test_mask.sum() > 0
    corrupted.loc[test_mask, "label_excess_20d"] = 1 - corrupted.loc[test_mask, "label_excess_20d"]
    corrupted.loc[test_mask, "excess_return_20d"] = -corrupted.loc[test_mask, "excess_return_20d"]
    corrupted.loc[test_mask, "forward_return_20d"] = -corrupted.loc[test_mask, "forward_return_20d"]
    corrupted.loc[test_mask, "label_return_20d"] = 1 - corrupted.loc[test_mask, "label_return_20d"]

    pert = _run_outer(corrupted, year)
    pert_folds = pd.DataFrame(pert["fold_rows"]).set_index(["setup", "inner_validation_year"]).sort_index()
    pert_cands = pd.DataFrame(pert["candidate_rows"]).set_index("setup").sort_index()

    # Inner-fold validation metrics are byte-identical.
    for col in ("val_top_decile_excess", "val_auc", "val_precision_top_decile"):
        pd.testing.assert_series_equal(base_folds[col], pert_folds[col], check_names=False)

    # Aggregated validation metrics and the selection are byte-identical.
    for col in ("mean_val_top_decile_excess", "mean_val_auc", "positive_val_folds", "selected"):
        pd.testing.assert_series_equal(base_cands[col], pert_cands[col], check_names=False)

    # The corruption demonstrably took effect on the (selected) outer-test metrics.
    moved = (base_cands["test_top_decile_excess"].fillna(-999) != pert_cands["test_top_decile_excess"].fillna(-999)) | (
        base_cands["test_auc"].fillna(-999) != pert_cands["test_auc"].fillna(-999)
    )
    assert moved.any()


def test_inner_validation_years_strictly_before_outer():
    events = _synthetic_events()
    year = 2022
    result = _run_outer(events, year)
    folds = pd.DataFrame(result["fold_rows"])
    assert (folds["inner_validation_year"] < year).all()
    assert sorted(folds["inner_validation_year"].unique()) == [2019, 2020, 2021]


def test_inner_training_precedes_validation():
    events = _synthetic_events()
    result = _run_outer(events, 2022)
    folds = pd.DataFrame(result["fold_rows"])
    assert (folds["inner_train_year_max"] < folds["inner_validation_year"]).all()
    assert (folds["inner_train_year_min"] <= folds["inner_train_year_max"]).all()


def test_only_selected_candidate_has_outer_test_metrics():
    events = _synthetic_events()
    result = _run_outer(events, 2022)
    cands = pd.DataFrame(result["candidate_rows"])
    test_cols = ["test_auc", "test_precision_top_decile", "test_top_decile_excess"]
    assert int(cands["selected"].sum()) == 1
    assert cands[cands["selected"]][test_cols].notna().any(axis=None)
    assert cands[~cands["selected"]][test_cols].isna().all(axis=None)
    assert cands[cands["selected"]].iloc[0]["refit_on"] == "all rows before Y (<= Y-1)"


def test_outer_test_scored_exactly_once_after_selection(monkeypatch):
    import nested_walkforward_selection as nws

    events = _synthetic_events()
    order = {"n": 0}
    eval_calls: list[tuple[str, int]] = []
    score_orders: list[int] = []
    real_evaluate = nws.evaluate
    real_score = nws.score_model

    def traced_evaluate(frame, scores, **kwargs):
        order["n"] += 1
        eval_calls.append((frame.attrs.get("split"), order["n"]))
        return real_evaluate(frame, scores, **kwargs)

    def traced_score(model, x):
        order["n"] += 1
        score_orders.append(order["n"])
        return real_score(model, x)

    monkeypatch.setattr(nws, "evaluate", traced_evaluate)
    monkeypatch.setattr(nws, "score_model", traced_score)

    pool = STRUCTURAL_CANDIDATES
    nws.run_outer_year(
        events,
        2022,
        top_tickers=100,
        top_names=50,
        candidates=pool,
    )

    n_candidates = len(pool)
    n_folds = 3  # inner validation on 2019/2020/2021 (>= 3 earlier training years each)
    inner_eval_orders = [o for split, o in eval_calls if split == "inner_validation"]
    outer_eval_orders = [o for split, o in eval_calls if split == "outer_test"]

    assert len(inner_eval_orders) == n_candidates * n_folds
    assert len(outer_eval_orders) == 1  # outer test scored exactly once
    assert min(outer_eval_orders) > max(inner_eval_orders)  # after all inner folds (after selection)
    assert len(score_orders) == n_candidates * n_folds + 1
    assert max(score_orders) > max(inner_eval_orders)


def test_outer_year_skipped_when_too_few_inner_folds():
    events = _synthetic_events()  # years 2016-2022, default 3 earlier-training-years rule
    # Outer 2020: only 2019 has >= 3 earlier training years -> 1 fold < 2 -> skip.
    result = _run_outer(events, 2020)
    assert result["skipped"]
    assert "feasible inner validation year" in result["reason"]
    assert "earlier training years" in result["reason"]
    assert result["candidate_rows"] == []


def test_run_nested_cv_skips_and_reports():
    events = _synthetic_events()
    results, folds, selected, skipped = run_nested_cv(
        events,
        start_test_year=2020,
        end_test_year=2022,
        top_tickers=100,
        top_names=50,
        candidates=STRUCTURAL_CANDIDATES,
    )
    # 2020 skipped (1 feasible fold); 2021 and 2022 produced.
    assert 2021 in selected and 2022 in selected and 2020 not in selected
    assert any(s["outer_test_year"] == 2020 for s in skipped)
    assert set(results["setup"]) == {c["setup"] for c in STRUCTURAL_CANDIDATES}
    assert int(results["selected"].sum()) == 2  # one winner per produced outer year
    assert 2017 not in set(folds["inner_validation_year"])  # too little history, excluded


def test_candidate_pool_includes_edited_feature_variants():
    import ml.nested_walkforward_selection as nw
    setups = {c["setup"] for c in nw.CANDIDATES}
    # each model's edit competes against its control
    for s in ["gaussian_nb", "gaussian_nb_log1p", "logistic_l2",
              "logistic_l2_tweaked_c0_1", "logistic_l2_tweaked_c1",
              "logistic_l2_tweaked_c10", "xgboost",
              "xgboost_tweaked", "hist_gb", "hist_gb_tweaked",
              "shallow_mlp_unscaled", "shallow_mlp_focused"]:
        assert s in setups


def test_tweaked_logistic_candidates_use_tailored_matrix_and_registered_c():
    import ml.nested_walkforward_selection as nw

    events = _synthetic_events()
    prepared = nw._prepare(
        events,
        events["year"] <= 2020,
        events["year"] == 2021,
        top_tickers=100,
        top_names=50,
    )
    assert prepared is not None
    fit_frame, eval_frame = prepared

    generic_fit, _generic_eval, generic_n = nw._matrices(
        "logistic_l2", fit_frame, eval_frame
    )
    tailored_fit, _tailored_eval, tailored_n = nw._matrices(
        "logistic_l2_tweaked_c1", fit_frame, eval_frame
    )
    assert tailored_n < generic_n
    assert tailored_fit.shape[1] == tailored_n
    assert generic_fit.shape[1] == generic_n
    assert nw._candidate_model("logistic_l2_tweaked_c0_1").get_params()["C"] == 0.1
    assert nw._candidate_model("logistic_l2_tweaked_c1").get_params()["C"] == 1.0
    assert nw._candidate_model("logistic_l2_tweaked_c10").get_params()["C"] == 10.0


def test_tweaked_tree_candidate_models_enable_native_categoricals():
    import ml.nested_walkforward_selection as nw
    xgb = nw._candidate_model("xgboost_tweaked")
    hgb = nw._candidate_model("hist_gb_tweaked")
    assert xgb.get_params().get("enable_categorical") is True
    assert hgb.get_params().get("categorical_features") == "from_dtype"
    # generic tree control does NOT enable native categoricals
    assert nw._candidate_model("xgboost").get_params().get("enable_categorical") in (False, None)
