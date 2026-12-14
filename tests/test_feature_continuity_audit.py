"""Regression tests for the historical/live feature continuity audit.

The synthetic detector tests guard against placeholder-only or unexpectedly
constant default features in evaluation years, while allowing legitimate
cold-start (early-history) cases. The DB-backed tests are POST-FIX continuity
assertions: they confirm the combined-dataset enrichment
(``ml_core.point_in_time.enrich_combined_history``, wired into
``load_combined_events``) gives live rows real cross-boundary history instead
of the raw view's placeholders. They replace the earlier before-fix
characterization tests.
"""
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ML_DIR = Path(__file__).resolve().parents[1] / "ml"
sys.path.insert(0, str(ML_DIR / "interpretability"))

from audit_feature_continuity import (  # noqa: E402
    AUDIT_FEATURES,
    NEUTRAL_VALUES,
    build_audit,
    detect_default_feature_issues,
)
from ml_core.datasets import HISTORICAL_END, LIVE_START, read_labeled_events  # noqa: E402
from ml_core.point_in_time import enrich_combined_history  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
DB_PATH = REPO / "data" / "ptr.db"

POLITICIAN_FEATURES = (
    "politician_prior_known_trades_disclosure",
    "politician_skill_score_disclosure",
    "politician_prior_known_trades_trade",
    "politician_skill_score_trade",
)


def _enriched_combined() -> pd.DataFrame:
    """Build the combined frame the way load_combined_events does and apply the
    point-in-time enrichment (without the slower committee/VIX joins)."""
    conn = sqlite3.connect(DB_PATH)
    historical = read_labeled_events(conn, "ml_baseline_events_spycandidate", "historical")
    live = read_labeled_events(conn, "ml_live_events_spyclean", "live_pipeline")
    conn.close()
    historical = historical[historical["filed_date"] <= HISTORICAL_END]
    live = live[live["filed_date"] >= LIVE_START]
    combined = pd.concat([historical, live], ignore_index=True, sort=False)
    combined = combined.sort_values(["filed_date", "row_source", "source_purchase_id"]).reset_index(drop=True)
    enriched = enrich_combined_history(combined)
    enriched["year"] = pd.to_datetime(enriched["filed_date"]).dt.year
    enriched["source"] = enriched["row_source"].map(
        {"historical": "historical", "live_pipeline": "live"}
    )
    return enriched


def synthetic_frame(source: str, year: int, values: dict[str, np.ndarray]) -> pd.DataFrame:
    n = len(next(iter(values.values())))
    base = {
        "filed_date": pd.to_datetime([f"{year}-06-01"] * n),
        "year": year,
        "source": source,
    }
    for feat in AUDIT_FEATURES:
        base[feat] = values.get(feat, np.full(n, NEUTRAL_VALUES[feat]))
    return pd.DataFrame(base)


# --- detector unit tests (synthetic) ----------------------------------------

def test_detector_flags_constant_placeholder_in_eval_year():
    rng = np.random.default_rng(0)
    frame = synthetic_frame(
        "live",
        2024,
        {
            # politician features left at their neutral placeholders (constant).
            "ticker_prior_trades_1y": rng.integers(0, 20, 200).astype(float),
        },
    )
    audit = build_audit(frame)
    issues = detect_default_feature_issues(audit, eval_years=(2024,), source="live")
    flagged = {i["feature"] for i in issues}
    assert "politician_skill_score_disclosure" in flagged
    assert "politician_prior_known_trades_trade" in flagged
    # ticker feature varies, so it is not flagged.
    assert "ticker_prior_trades_1y" not in flagged
    # All politician flags are recognised as placeholders.
    placeholders = {i["feature"] for i in issues if i["is_placeholder"]}
    assert placeholders == flagged


def test_detector_allows_legitimate_early_history():
    # First year of a fresh source: prior-trade count is genuinely all-zero.
    frame = synthetic_frame(
        "live",
        2024,
        {"ticker_prior_trades_1y": np.zeros(200)},
    )
    audit = build_audit(frame)
    early = frozenset({("ticker_prior_trades_1y", "live", 2024)})
    issues = detect_default_feature_issues(
        audit, eval_years=(2024,), source="live", early_history=early
    )
    assert all(i["feature"] != "ticker_prior_trades_1y" for i in issues)
    # Without the exemption it WOULD be flagged (all-zero == constant).
    unexempt = detect_default_feature_issues(audit, eval_years=(2024,), source="live")
    assert any(i["feature"] == "ticker_prior_trades_1y" for i in unexempt)


def test_detector_ignores_varying_features():
    rng = np.random.default_rng(1)
    frame = synthetic_frame(
        "live",
        2025,
        {feat: rng.uniform(0.1, 0.9, 300) for feat in AUDIT_FEATURES},
    )
    audit = build_audit(frame)
    issues = detect_default_feature_issues(audit, eval_years=(2025,), source="live")
    assert issues == []


def test_detector_respects_min_rows():
    # A tiny, constant slice is not flagged (could be a sparse legitimate year).
    frame = synthetic_frame("live", 2026, {"ticker_prior_trades_1y": np.zeros(10)})
    audit = build_audit(frame)
    issues = detect_default_feature_issues(
        audit, eval_years=(2026,), source="live", min_rows=50
    )
    assert issues == []


# --- POST-FIX continuity assertions against the live DB -----------------------

@pytest.mark.skipif(not DB_PATH.exists(), reason="ptr.db not present")
def test_live_politician_features_have_real_history_after_fix():
    """After enrichment, the four politician features are no longer constant
    placeholders in any live evaluation year: live rows inherit prior
    historical trades, so the features vary."""
    enriched = _enriched_combined()
    live_years = tuple(sorted(enriched[enriched["source"] == "live"]["year"].unique()))
    assert live_years, "expected live rows in the combined frame"

    audit = build_audit(enriched)
    issues = detect_default_feature_issues(audit, eval_years=live_years, source="live")
    constant_politician = {i["feature"] for i in issues} & set(POLITICIAN_FEATURES)
    assert not constant_politician, (
        f"politician features still constant in live years: {sorted(constant_politician)}"
    )

    # Each politician feature now takes many distinct values and is far from
    # being all-neutral in the first live year.
    first_live = audit[(audit["source"] == "live") & (audit["year"] == int(LIVE_START.year))].set_index("feature")
    for feature in POLITICIAN_FEATURES:
        row = first_live.loc[feature]
        assert int(row["n_unique"]) > 5, feature
        assert float(row["neutral_rate"]) < 0.9, feature


@pytest.mark.skipif(not DB_PATH.exists(), reason="ptr.db not present")
def test_ticker_prior_trades_continuous_across_boundary_after_fix():
    """After enrichment, ticker_prior_trades_1y no longer restarts: the first
    live year's zero-rate is close to the last historical year's, because the
    365-day window now spans the boundary."""
    enriched = _enriched_combined()
    audit = build_audit(enriched).set_index(["source", "year", "feature"])

    hist_2023 = audit.loc[("historical", int(HISTORICAL_END.year), "ticker_prior_trades_1y")]
    live_2024 = audit.loc[("live", int(LIVE_START.year), "ticker_prior_trades_1y")]
    # Continuity: zero-rate gap shrinks to well under the pre-fix 0.18 break.
    assert abs(float(live_2024["zero_rate"]) - float(hist_2023["zero_rate"])) < 0.1
    # And the first live year is not a degenerate restart (mean recovers).
    assert float(live_2024["mean"]) > 0.6 * float(hist_2023["mean"])
