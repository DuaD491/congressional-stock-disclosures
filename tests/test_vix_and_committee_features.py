"""Pure-function tests for the VIX and committee-sector feature modules."""
import numpy as np
import pytest

from committee_sector_features import SECTOR_BUCKETS, committee_buckets, normalize_chamber
from vix_features import VixSeries, _change, _idx_on_or_before, _level, vix_regime


# --- VIX -----------------------------------------------------------------------

def series():
    dates = np.array(
        ["2021-01-04", "2021-01-05", "2021-01-06", "2021-01-07", "2021-01-08"],
        dtype="datetime64[D]",
    )
    closes = np.array([20.0, 22.0, 21.0, 25.0, 24.0])
    return VixSeries(dates=dates, closes=closes)


def test_idx_on_or_before_uses_last_known_close():
    s = series()
    # Saturday 2021-01-09 -> last close Friday 2021-01-08 (no lookahead).
    assert _idx_on_or_before(s, "2021-01-09") == 4
    assert _idx_on_or_before(s, "2021-01-04") == 0
    assert _idx_on_or_before(s, "2021-01-01") is None
    assert _idx_on_or_before(s, None) is None


def test_change_and_level():
    s = series()
    assert _level(s, 3) == 25.0
    assert _change(s, 3, 2) == pytest.approx(25.0 / 22.0 - 1.0)
    # Not enough history for the window.
    assert _change(s, 1, 5) is None


@pytest.mark.parametrize(
    "level,regime",
    [(None, "unknown"), (10.0, "low"), (14.99, "low"), (15.0, "normal"), (24.99, "normal"), (25.0, "high"), (60.0, "high")],
)
def test_vix_regime_boundaries(level, regime):
    assert vix_regime(level) == regime


# --- committee buckets -----------------------------------------------------------

def test_committee_buckets_keyword_mapping():
    assert "finance" in committee_buckets("Committee on Banking", "", "")
    assert "healthcare" in committee_buckets("", "Subcommittee on Health", "")
    assert "defense_industrials" in committee_buckets("Armed Services", "", "")
    assert committee_buckets("", "", "") == frozenset()


def test_sector_buckets_reference_known_bucket_names():
    all_buckets = {
        "finance", "housing_real_estate", "healthcare", "energy_resources",
        "defense_industrials", "transportation", "technology_communications",
        "legal_regulatory", "agriculture", "consumer",
    }
    for sector, buckets in SECTOR_BUCKETS.items():
        assert buckets <= all_buckets, f"{sector} references unknown bucket"


def test_normalize_chamber():
    assert normalize_chamber(" house ") == "House"
    assert normalize_chamber("SENATE") == "Senate"
    assert normalize_chamber(None) == ""
