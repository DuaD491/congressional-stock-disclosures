"""DB-free tests for the fixed federal-election-window feature."""
import pandas as pd
import pytest

from political_calendar_experiment import VARIANTS, build_parser
from ml_core.political_calendar_features import (
    ELECTION_FLAG,
    add_election_window_feature,
    election_flag,
    federal_general_election_date,
)


# --- election dates + window boundaries -------------------------------------

def test_federal_general_election_dates():
    assert federal_general_election_date(2020) == pd.Timestamp("2020-11-03")
    assert federal_general_election_date(2022) == pd.Timestamp("2022-11-08")
    assert federal_general_election_date(2024) == pd.Timestamp("2024-11-05")
    assert federal_general_election_date(2026) == pd.Timestamp("2026-11-03")
    assert federal_general_election_date(2023) is None  # odd year: no federal general


def test_election_flag_window_boundaries():
    # 2024 election = 2024-11-05; window 60d -> earliest included is 2024-09-06.
    dates = ["2024-11-05", "2024-09-06", "2024-09-05", "2024-11-06", "2023-10-15", None]
    flags = election_flag(dates, window_days=60).tolist()
    assert flags == [1, 1, 0, 0, 0, 0]  # on-day, exactly 60d, 61d out, after, odd-year, NaT


# --- output schema ----------------------------------------------------------

def test_add_features_output_schema():
    frame = pd.DataFrame({"filed_date": ["2024-09-10"]})
    out = add_election_window_feature(frame, window_days=60)
    assert ELECTION_FLAG in out.columns
    assert out[ELECTION_FLAG].iloc[0] == 1
    assert set(out[ELECTION_FLAG].unique()) <= {0, 1}


def test_feature_rejects_retrospective_window_tuning():
    frame = pd.DataFrame({"filed_date": ["2024-09-10"]})
    with pytest.raises(ValueError, match="fixes window_days at 60"):
        add_election_window_feature(frame, window_days=30)


def test_feature_requires_filed_date():
    with pytest.raises(KeyError, match="filed_date"):
        add_election_window_feature(pd.DataFrame({"year": [2024]}))


def test_experiment_variants_are_fixed_and_session_feature_is_dropped():
    assert VARIANTS == {
        "current": ((), ()),
        "election_plus_month": ((ELECTION_FLAG,), ()),
        "election_no_month": ((ELECTION_FLAG,), ("filed_month",)),
    }
    parser = build_parser()
    option_strings = {
        option
        for action in parser._actions
        for option in action.option_strings
    }
    assert "--window-days" not in option_strings
    assert "--session-calendar" not in option_strings
