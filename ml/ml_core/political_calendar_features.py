"""Point-in-time federal-election feature based only on the disclosure date.

``within_60d_before_general_election`` is 1 when the disclosure date is within
the fixed 60-calendar-day period ending on a U.S. federal general election.
It is 0 otherwise.

FEC federal general election date rule (used here, deterministic): the Tuesday
after the first Monday in November of EVEN-numbered years. So the relevant
elections in-sample are 2014, 2016, 2018, 2020, 2022, 2024, 2026-11-03. No
external file is needed for elections.

The broader chamber-session feature was deliberately dropped: a single
in-session date does not adequately represent congressional activity and
requires a separate, fully validated daily House/Senate calendar study.
"""
from __future__ import annotations

import pandas as pd

ELECTION_FLAG = "within_60d_before_general_election"


def federal_general_election_date(year) -> pd.Timestamp | None:
    """Tuesday after the first Monday in November of an even year, else None.
    Accepts int, float (e.g. 2024.0 from a NaT-containing column), or NaN."""
    if year is None or (isinstance(year, float) and pd.isna(year)):
        return None
    year = int(year)
    if year % 2 != 0:
        return None
    day = pd.Timestamp(year, 11, 1)
    while day.dayofweek != 0:  # advance to the first Monday
        day += pd.Timedelta(days=1)
    return day + pd.Timedelta(days=1)  # the following Tuesday


def election_flag(filed_dates, *, window_days: int = 60) -> pd.Series:
    """1 when filed_date is in [election-window_days, election] for its year's
    federal general election; 0 otherwise. Vectorized, index preserved."""
    filed = pd.to_datetime(pd.Series(filed_dates).reset_index(drop=True), errors="coerce").dt.normalize()
    elec = filed.dt.year.map(federal_general_election_date)
    delta = (pd.to_datetime(elec) - filed).dt.days
    flag = ((delta >= 0) & (delta <= window_days)).fillna(False).astype(int)
    flag.index = pd.Series(filed_dates).index
    return flag


def add_election_window_feature(
    frame: pd.DataFrame, *, window_days: int = 60
) -> pd.DataFrame:
    """Append the fixed election-window flag without changing existing rows."""
    if window_days != 60:
        raise ValueError(
            "this pre-registered experiment fixes window_days at 60; "
            "do not tune the window retrospectively"
        )
    if "filed_date" not in frame.columns:
        raise KeyError("filed_date is required for the election-window feature")
    data = frame.copy()
    data[ELECTION_FLAG] = election_flag(data["filed_date"], window_days=window_days).to_numpy()
    return data
