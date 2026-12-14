"""Projected-earnings-window feature (council Slot 4, stage 3 — tradable).

The attribution gate showed earnings events INTERACT with selection: among the
model's picks, event-window trades earn +4.74% vs +2.17% mean excess, and the
picks' largest daily moves coincide with earnings dates at ~2.4x chance. This
module builds the point-in-time feature: at entry time, is the stock's NEXT
expected earnings event likely to fall inside the 20-session hold?

Projection uses PAST filings only (strictly before the entry date): the last
earnings event (8-K item 2.02 results release or an original 10-Q/10-K filing)
plus the company's own median inter-event gap, rolled forward past the entry
date. Constants fixed a priori: >= 2 prior events required (else flag 0),
median over the last <= 8 gaps, +7 calendar days jitter tolerance at the
window end. No information dated after the entry date is used.
"""
import numpy as np
import pandas as pd

from ml_core.design import _standardize
from ml_core.gnb_features import build_gnb_design_matrices

EARNINGS_FLAG_COL = "earnings_window_projected"
JITTER_DAYS = 7
MIN_PRIOR_EVENTS = 2
MAX_GAPS = 8
EVENT_CLUSTER_DAYS = 21


def collapse_earnings_cycles(
    dates: np.ndarray,
    *,
    cluster_days: int = EVENT_CLUSTER_DAYS,
) -> np.ndarray:
    """Collapse release/report filings from one earnings cycle to one anchor.

    An item-2.02 8-K and the corresponding 10-Q/10-K often arrive days apart.
    Treating both as independent cadence events creates artificial short gaps.
    Sorted dates within ``cluster_days`` of the cycle's first filing are
    represented by that first public filing.
    """
    unique = np.sort(np.unique(np.asarray(dates, dtype="datetime64[ns]")))
    if unique.size == 0:
        return unique
    anchors = [unique[0]]
    for date in unique[1:]:
        gap = int((date - anchors[-1]).astype("timedelta64[D]").astype(int))
        if gap > cluster_days:
            anchors.append(date)
    return np.asarray(anchors, dtype="datetime64[ns]")


def load_earnings_event_dates(path: str) -> dict[str, np.ndarray]:
    """Ticker -> sorted unique event dates (results 8-K + original 10-Q/10-K)."""
    df = pd.read_csv(path, dtype={"ticker": str})
    original = ~df["form"].astype(str).str.endswith("/A")
    keep = original & (
        (df["is_results_8k"] == 1) | df["form"].isin(["10-Q", "10-K"])
    )
    df = df[keep].copy()
    df["date"] = pd.to_datetime(df["filing_date"])
    return {
        ticker: collapse_earnings_cycles(group["date"].unique())
        for ticker, group in df.groupby(df["ticker"].str.upper())
    }


def project_next_event(
    dates: np.ndarray,
    entry: np.datetime64,
) -> np.datetime64 | None:
    """Next expected event date, from events strictly BEFORE ``entry`` only."""
    past_end = int(np.searchsorted(dates, entry, side="left"))
    past = dates[:past_end]
    if past.size < MIN_PRIOR_EVENTS:
        return None
    gaps = np.diff(past[-(MAX_GAPS + 1):]).astype("timedelta64[D]").astype(int)
    gaps = gaps[gaps > 0]
    if gaps.size == 0:
        return None
    gap = np.timedelta64(int(np.median(gaps)), "D")
    projected = past[-1] + gap
    guard = 0
    while projected < entry and guard < 12:
        projected = projected + gap
        guard += 1
    return projected


def attach_projected_earnings_flag(
    events: pd.DataFrame,
    events_map: dict[str, np.ndarray],
    *,
    jitter_days: int = JITTER_DAYS,
) -> pd.DataFrame:
    """Adds EARNINGS_FLAG_COL: 1 iff the projected next event falls within
    [entry_date, exit_date + jitter]. Rows without enough prior filings (or an
    unmapped ticker) get 0 — the conservative 'no known catalyst' state."""
    out = events.copy()
    entry = pd.to_datetime(out["entry_date"]).to_numpy()
    exit_ = pd.to_datetime(out["exit_date"]).to_numpy()
    tickers = out["ticker_normalized"].astype(str).str.upper().to_numpy()
    jitter = np.timedelta64(int(jitter_days), "D")
    flags = np.zeros(len(out), dtype=float)
    for i, (t, a, b) in enumerate(zip(tickers, entry, exit_)):
        dates = events_map.get(t)
        if dates is None or pd.isna(a) or pd.isna(b):
            continue
        projected = project_next_event(dates, a)
        if projected is not None and a <= projected <= b + jitter:
            flags[i] = 1.0
    out[EARNINGS_FLAG_COL] = flags
    return out


def projection_quality(
    frame: pd.DataFrame,
    events_map: dict[str, np.ndarray],
) -> dict[str, float]:
    """Sensitivity/precision of the projected flag against ACTUAL in-window
    events (diagnostic only; actual dates are not used by the feature)."""
    entry = pd.to_datetime(frame["entry_date"]).to_numpy()
    exit_ = pd.to_datetime(frame["exit_date"]).to_numpy()
    tickers = frame["ticker_normalized"].astype(str).str.upper().to_numpy()
    actual = np.zeros(len(frame), dtype=bool)
    mapped = np.zeros(len(frame), dtype=bool)
    for i, (t, a, b) in enumerate(zip(tickers, entry, exit_)):
        dates = events_map.get(t)
        if dates is None or pd.isna(a) or pd.isna(b):
            continue
        mapped[i] = True
        lo = np.searchsorted(dates, a, side="left")
        hi = np.searchsorted(dates, b, side="right")
        actual[i] = hi > lo
    flag = frame[EARNINGS_FLAG_COL].to_numpy(dtype=bool)
    flag_eval = flag[mapped]
    actual_eval = actual[mapped]
    tp = int((flag_eval & actual_eval).sum())
    return {
        "n": int(len(frame)),
        "mapped_n": int(mapped.sum()),
        "coverage": float(mapped.mean()),
        "flag_rate": float(flag_eval.mean()) if mapped.any() else float("nan"),
        "actual_rate": float(actual_eval.mean()) if mapped.any() else float("nan"),
        "sensitivity": float(tp / max(actual_eval.sum(), 1)),
        "precision": float(tp / max(flag_eval.sum(), 1)),
    }


def build_earnings_gnb_design_matrices(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    *,
    include_flag: bool,
    flag_copies: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Plain log1p GNB matrix, optionally extended by copied event flags.

    ``flag_copies > 1`` is an intentional retrospective weighting diagnostic:
    Gaussian NB treats the identical columns as independent evidence.
    """
    train_x, validation_x, test_x, names = build_gnb_design_matrices(
        train, validation, test, variant="log1p"
    )
    if not include_flag:
        return train_x, validation_x, test_x, names
    if flag_copies < 1:
        raise ValueError("flag_copies must be at least 1 when include_flag=True")
    cols = [EARNINGS_FLAG_COL]
    tr, va, te = _standardize(
        train[cols].astype(float), validation[cols].astype(float), test[cols].astype(float)
    )
    tr_flag = np.repeat(tr.to_numpy(dtype=float), flag_copies, axis=1)
    va_flag = np.repeat(va.to_numpy(dtype=float), flag_copies, axis=1)
    te_flag = np.repeat(te.to_numpy(dtype=float), flag_copies, axis=1)
    flag_names = (
        cols
        if flag_copies == 1
        else [f"{EARNINGS_FLAG_COL}__copy{i + 1}" for i in range(flag_copies)]
    )
    return (
        np.hstack([train_x, tr_flag]),
        np.hstack([validation_x, va_flag]),
        np.hstack([test_x, te_flag]),
        [*names, *flag_names],
    )


def tilt_selection(scores: np.ndarray, flags: np.ndarray, *, pool_share: float = 0.125,
                   take_share: float = 0.10) -> np.ndarray:
    """Selection-tilt candidate (constants fixed a priori): widen the candidate
    pool to the top ``pool_share`` by score, then fill the usual top-decile-
    sized selection preferring FLAGGED trades (by score), topping up with
    unflagged (by score). Returns a boolean mask over the input rows."""
    n = len(scores)
    n_take = max(int(np.ceil(take_share * n)), 1)
    n_pool = max(int(np.ceil(pool_share * n)), n_take)
    order = np.argsort(-scores, kind="stable")
    pool = order[:n_pool]
    flagged = [i for i in pool if flags[i] > 0]
    unflagged = [i for i in pool if flags[i] <= 0]
    chosen = (flagged + unflagged)[:n_take]
    mask = np.zeros(n, dtype=bool)
    mask[chosen] = True
    return mask
