"""Fail-closed integrity checks for labeled congressional-trade events.

The checks in this module are intentionally independent of model training. An
event is valid only when the stock and SPY use the same market-calendar entry
and exit sessions, all stored prices exist on those exact sessions, and every
derived return, label, and momentum value can be reproduced from those prices.

Missing price coverage is not silently repaired by moving to a later stock
observation. Builders should retain such disclosures as unresolved rows with a
``missing_reason``; a row carrying a label must pass every ERROR-level check.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable

import numpy as np
import pandas as pd

from ml_core.feature_config import (
    BASE_NUMERIC_COLS,
    DEFAULT_CATEGORICAL_COLS,
    MOMENTUM_SEPARATE_COLS,
)
from ml_core.point_in_time import (
    POLITICIAN_SKILL_NEUTRAL_RATE,
    POLITICIAN_SKILL_SHRINKAGE,
    politician_name_key,
)


MOMENTUM_WINDOWS = (5, 20, 60, 120)
MOMENTUM_WEIGHTS = {5: 0.1, 20: 0.4, 60: 0.3, 120: 0.2}
RETURN_TOLERANCE = 1e-9
PRICE_TOLERANCE = 1e-8

# Every reason either builder is allowed to stamp on an unresolved row. A row
# without a label MUST carry one of these; anything else is an undocumented
# failure mode the audit refuses to accept.
ALLOWED_MISSING_REASONS = frozenset(
    {
        "missing_security_id", "missing_price_history", "missing_entry_price",
        "missing_exit_price", "negative_disclosure_delay", "missing_benchmark",
        "missing_benchmark_history", "benchmark_history_starts_after_filing",
        "missing_benchmark_entry", "missing_benchmark_exit",
        "missing_exact_entry_session", "missing_exact_exit_session",
        "missing_filed_date", "missing_ticker",
    }
)
_BENCHMARK_MISSING_REASONS = frozenset(
    {
        "missing_benchmark", "missing_benchmark_history",
        "benchmark_history_starts_after_filing", "missing_benchmark_entry",
        "missing_benchmark_exit",
    }
)


@dataclass(frozen=True)
class IntegrityIssue:
    source: str
    source_purchase_id: object
    ticker: object
    check: str
    severity: str
    actual: object
    expected: object
    detail: str


def _issue(
    issues: list[IntegrityIssue],
    row: pd.Series,
    *,
    source: str,
    check: str,
    actual: object,
    expected: object,
    detail: str,
    severity: str = "error",
) -> None:
    issues.append(
        IntegrityIssue(
            source=source,
            source_purchase_id=row.get("source_purchase_id"),
            ticker=row.get("ticker_normalized", row.get("ticker")),
            check=check,
            severity=severity,
            actual=actual,
            expected=expected,
            detail=detail,
        )
    )


def issues_frame(issues: Iterable[IntegrityIssue]) -> pd.DataFrame:
    columns = list(IntegrityIssue.__dataclass_fields__)
    return pd.DataFrame([asdict(issue) for issue in issues], columns=columns)


def _close(actual: object, expected: object, tolerance: float) -> bool:
    try:
        a = float(actual)
        e = float(expected)
    except (TypeError, ValueError):
        return False
    return np.isfinite(a) and np.isfinite(e) and abs(a - e) <= tolerance


def _return(start: float, end: float) -> float:
    return float(end / start - 1.0)


def _price_maps(prices: pd.DataFrame) -> dict[str, pd.DataFrame]:
    required = {"ticker_normalized", "date", "close"}
    missing = required - set(prices.columns)
    if missing:
        raise ValueError(f"price frame missing columns: {sorted(missing)}")
    clean = prices.loc[:, ["ticker_normalized", "date", "close"]].copy()
    clean["date"] = pd.to_datetime(clean["date"], errors="coerce").dt.normalize()
    clean["close"] = pd.to_numeric(clean["close"], errors="coerce")
    clean = clean.dropna(subset=["ticker_normalized", "date", "close"])
    duplicates = clean.duplicated(["ticker_normalized", "date"], keep=False)
    if duplicates.any():
        examples = clean.loc[duplicates, ["ticker_normalized", "date"]].head(5)
        raise ValueError(f"duplicate ticker/date prices; examples={examples.to_dict('records')}")
    return {
        str(ticker): group.sort_values("date").reset_index(drop=True)
        for ticker, group in clean.groupby("ticker_normalized", sort=False)
    }


def expected_market_window(
    benchmark: pd.DataFrame,
    filed_date: object,
    *,
    holding_days: int = 20,
    entry_timing: str = "same_close",
) -> tuple[pd.Timestamp, pd.Timestamp] | None:
    """Return the benchmark-calendar entry and exit sessions for one filing."""
    if entry_timing not in {"same_close", "next_close"}:
        raise ValueError(f"unsupported entry_timing={entry_timing!r}")
    filed = pd.to_datetime(filed_date, errors="coerce")
    if pd.isna(filed):
        return None
    dates = benchmark["date"].to_numpy(dtype="datetime64[ns]")
    if not len(dates) or np.datetime64(filed.normalize()) < dates[0]:
        # A series that starts after the filing does not establish that the
        # first stored bar was the next market session.
        return None
    side = "left" if entry_timing == "same_close" else "right"
    entry_idx = int(np.searchsorted(dates, np.datetime64(filed.normalize()), side=side))
    exit_idx = entry_idx + holding_days
    if entry_idx >= len(dates) or exit_idx >= len(dates):
        return None
    return pd.Timestamp(dates[entry_idx]).normalize(), pd.Timestamp(dates[exit_idx]).normalize()


def audit_event_rows(
    events: pd.DataFrame,
    prices: pd.DataFrame,
    *,
    source: str,
    benchmark_ticker: str = "SPY",
    holding_days: int = 20,
    entry_timing: str = "same_close",
) -> pd.DataFrame:
    """Reproduce and verify every labeled event from raw daily closes.

    Unlabeled rows may be unresolved, but they must not claim
    ``price_target_available=1``. Labeled rows are checked against the common
    benchmark calendar rather than against the first later observation in the
    stock's own (possibly incomplete) series.
    """
    required = {
        "source_purchase_id", "ticker_normalized", "filed_date", "entry_date",
        "entry_close", "exit_date", "exit_close", "forward_return_20d",
        "benchmark_entry_date", "benchmark_entry_close", "benchmark_exit_date",
        "benchmark_exit_close", "benchmark_return_20d", "excess_return_20d",
        "label_return_20d", "label_excess_20d", "price_target_available",
    }
    missing = required - set(events.columns)
    if missing:
        raise ValueError(f"event frame missing columns: {sorted(missing)}")

    issues: list[IntegrityIssue] = []
    maps = _price_maps(prices)
    benchmark = maps.get(benchmark_ticker.upper())
    if benchmark is None or benchmark.empty:
        raise ValueError(f"benchmark {benchmark_ticker!r} has no price history")

    duplicate_ids = events["source_purchase_id"].duplicated(keep=False)
    for _, row in events.loc[duplicate_ids].iterrows():
        _issue(issues, row, source=source, check="duplicate_source_id", actual=row["source_purchase_id"],
               expected="unique", detail="Each source disclosure must map to at most one event row.")

    benchmark_by_date = benchmark.set_index("date")["close"]
    for _, row in events.iterrows():
        label = pd.to_numeric(pd.Series([row.get("label_excess_20d")]), errors="coerce").iloc[0]
        labeled = pd.notna(label)
        available = int(row.get("price_target_available") or 0)
        if not labeled:
            # price_target_available refers to the STOCK forward return. A row
            # may legitimately have that target while lacking a benchmark and
            # therefore lacking an SPY-excess label.
            forward = pd.to_numeric(
                pd.Series([row.get("forward_return_20d")]), errors="coerce"
            ).iloc[0]
            excess = pd.to_numeric(
                pd.Series([row.get("excess_return_20d")]), errors="coerce"
            ).iloc[0]
            if available and pd.isna(forward):
                _issue(issues, row, source=source, check="availability_without_stock_return",
                       actual=available, expected="forward_return_20d present",
                       detail="Stock target availability disagrees with the stored stock return.")
            if pd.notna(excess):
                _issue(issues, row, source=source, check="excess_return_without_label",
                       actual=excess, expected="label_excess_20d present",
                       detail="A computed excess return must have a binary label.")
            continue

        traded_ts = pd.to_datetime(row.get("traded_date"), errors="coerce")
        filed_ts = pd.to_datetime(row.get("filed_date"), errors="coerce")
        if pd.notna(traded_ts) and pd.notna(filed_ts) and filed_ts.normalize() < traded_ts.normalize():
            _issue(issues, row, source=source, check="labeled_negative_delay",
                   actual=int((filed_ts.normalize() - traded_ts.normalize()).days), expected=">= 0",
                   detail="A labeled row has trade date after filing date; source chronology requires it stay unresolved.")

        window = expected_market_window(
            benchmark,
            row.get("filed_date"),
            holding_days=holding_days,
            entry_timing=entry_timing,
        )
        if window is None:
            _issue(issues, row, source=source, check="benchmark_window_unavailable",
                   actual=row.get("filed_date"), expected="complete benchmark entry+exit window",
                   detail="A label exists outside the available benchmark calendar.")
            continue
        expected_entry, expected_exit = window
        actual_entry = pd.to_datetime(row.get("entry_date"), errors="coerce")
        actual_exit = pd.to_datetime(row.get("exit_date"), errors="coerce")
        if pd.isna(actual_entry) or actual_entry.normalize() != expected_entry:
            _issue(issues, row, source=source, check="entry_session", actual=row.get("entry_date"),
                   expected=expected_entry.date().isoformat(),
                   detail="Entry must be the registered benchmark-market session, not the first later stock bar.")
        if pd.isna(actual_exit) or actual_exit.normalize() != expected_exit:
            _issue(issues, row, source=source, check="exit_session", actual=row.get("exit_date"),
                   expected=expected_exit.date().isoformat(),
                   detail=f"Exit must be exactly {holding_days} benchmark trading sessions after entry.")
        if row.get("benchmark_entry_date") != expected_entry.date().isoformat():
            _issue(issues, row, source=source, check="benchmark_entry_session",
                   actual=row.get("benchmark_entry_date"), expected=expected_entry.date().isoformat(),
                   detail="Stock and benchmark must share the same entry session.")
        if row.get("benchmark_exit_date") != expected_exit.date().isoformat():
            _issue(issues, row, source=source, check="benchmark_exit_session",
                   actual=row.get("benchmark_exit_date"), expected=expected_exit.date().isoformat(),
                   detail="Stock and benchmark must share the same exit session.")

        stock = maps.get(str(row.get("ticker_normalized")))
        if stock is None:
            _issue(issues, row, source=source, check="stock_price_history", actual="missing",
                   expected="history for ticker", detail="Labeled row has no current stock price series.")
            continue
        stock_by_date = stock.set_index("date")["close"]
        if expected_entry not in stock_by_date.index or expected_exit not in stock_by_date.index:
            missing_dates = [d.date().isoformat() for d in (expected_entry, expected_exit) if d not in stock_by_date.index]
            _issue(issues, row, source=source, check="exact_stock_sessions", actual=missing_dates,
                   expected="stock closes on exact benchmark entry and exit sessions",
                   detail="Missing stock bars must produce an unresolved row; later bars cannot be substituted.")
            continue

        stock_entry = float(stock_by_date.loc[expected_entry])
        stock_exit = float(stock_by_date.loc[expected_exit])
        spy_entry = float(benchmark_by_date.loc[expected_entry])
        spy_exit = float(benchmark_by_date.loc[expected_exit])
        expected_stock_return = _return(stock_entry, stock_exit)
        expected_spy_return = _return(spy_entry, spy_exit)
        expected_excess = expected_stock_return - expected_spy_return

        scalar_checks = (
            ("entry_close", row.get("entry_close"), stock_entry, PRICE_TOLERANCE),
            ("exit_close", row.get("exit_close"), stock_exit, PRICE_TOLERANCE),
            ("benchmark_entry_close", row.get("benchmark_entry_close"), spy_entry, PRICE_TOLERANCE),
            ("benchmark_exit_close", row.get("benchmark_exit_close"), spy_exit, PRICE_TOLERANCE),
            ("forward_return_20d", row.get("forward_return_20d"), expected_stock_return, RETURN_TOLERANCE),
            ("benchmark_return_20d", row.get("benchmark_return_20d"), expected_spy_return, RETURN_TOLERANCE),
            ("excess_return_20d", row.get("excess_return_20d"), expected_excess, RETURN_TOLERANCE),
        )
        for check, actual, expected, tolerance in scalar_checks:
            if not _close(actual, expected, tolerance):
                _issue(issues, row, source=source, check=check, actual=actual, expected=expected,
                       detail="Stored value does not reproduce from exact daily closes.")

        expected_return_label = int(expected_stock_return > 0)
        expected_excess_label = int(expected_excess > 0)
        if row.get("label_return_20d") != expected_return_label:
            _issue(issues, row, source=source, check="label_return_20d", actual=row.get("label_return_20d"),
                   expected=expected_return_label, detail="Raw-return label disagrees with reproduced return.")
        if row.get("label_excess_20d") != expected_excess_label:
            _issue(issues, row, source=source, check="label_excess_20d", actual=row.get("label_excess_20d"),
                   expected=expected_excess_label, detail="SPY-excess label disagrees with reproduced excess return.")
        if available != 1:
            _issue(issues, row, source=source, check="price_target_available", actual=available,
                   expected=1, detail="A complete labeled row must declare its price target available.")

        stock_idx = int(stock.index[stock["date"].eq(expected_entry)][0])
        spy_idx = int(benchmark.index[benchmark["date"].eq(expected_entry)][0])

        # Pre-entry 5/20-session returns, reproduced from the exact closes.
        pre_checks: list[tuple[str, float]] = []
        if stock_idx >= 5:
            pre_checks.append(("pre_5d_return", _return(float(stock.iloc[stock_idx - 5]["close"]), stock_entry)))
        if stock_idx >= 20:
            pre_checks.append(("pre_20d_return", _return(float(stock.iloc[stock_idx - 20]["close"]), stock_entry)))
        if spy_idx >= 5:
            pre_checks.append(("benchmark_pre_5d_return", _return(float(benchmark.iloc[spy_idx - 5]["close"]), spy_entry)))
        if spy_idx >= 20:
            pre_checks.append(("benchmark_pre_20d_return", _return(float(benchmark.iloc[spy_idx - 20]["close"]), spy_entry)))
        for check, expected in pre_checks:
            if check in row.index and not _close(row.get(check), expected, RETURN_TOLERANCE):
                _issue(issues, row, source=source, check=check, actual=row.get(check), expected=expected,
                       detail="Pre-entry return does not reproduce from exact daily closes.")

        momentum_values: dict[int, float] = {}
        for days in MOMENTUM_WINDOWS:
            if stock_idx < days or spy_idx < days:
                continue
            stock_mom = _return(float(stock.iloc[stock_idx - days]["close"]), stock_entry)
            spy_mom = _return(float(benchmark.iloc[spy_idx - days]["close"]), spy_entry)
            momentum_values[days] = stock_mom - spy_mom
            column = f"excess_mom_{days}d"
            if column in row.index and not _close(row.get(column), momentum_values[days], RETURN_TOLERANCE):
                _issue(issues, row, source=source, check=column, actual=row.get(column),
                       expected=momentum_values[days], detail="Momentum does not reproduce from pre-entry closes.")
        if len(momentum_values) == len(MOMENTUM_WINDOWS) and "momentum_score" in row.index:
            expected_score = sum(MOMENTUM_WEIGHTS[d] * momentum_values[d] for d in MOMENTUM_WINDOWS)
            if not _close(row.get("momentum_score"), expected_score, RETURN_TOLERANCE):
                _issue(issues, row, source=source, check="momentum_score", actual=row.get("momentum_score"),
                       expected=expected_score, detail="Weighted momentum score is arithmetically inconsistent.")

    return issues_frame(issues)


def audit_active_features(frame: pd.DataFrame, *, source: str = "combined") -> pd.DataFrame:
    """Check domains and exact relationships for every active model feature."""
    issues: list[IntegrityIssue] = []
    required = list(dict.fromkeys(BASE_NUMERIC_COLS + MOMENTUM_SEPARATE_COLS + DEFAULT_CATEGORICAL_COLS))
    for column in required:
        if column not in frame.columns:
            placeholder = pd.Series({"source_purchase_id": None, "ticker_normalized": None})
            _issue(issues, placeholder, source=source, check=f"feature_missing:{column}", actual="absent",
                   expected="present", detail="Active feature is absent from the enriched model frame.")
    if any(column not in frame.columns for column in required):
        return issues_frame(issues)

    count_cols = [
        "ticker_prior_trades_1y", "politician_prior_known_trades_disclosure",
        "politician_prior_known_trades_trade", "co_trade_count_5d_public_known",
        "active_committee_count_trade_date", "committee_sector_match_count",
    ]
    for _, row in frame.iterrows():
        filed = pd.to_datetime(row.get("filed_date"), errors="coerce")
        traded = pd.to_datetime(row.get("traded_date"), errors="coerce")
        if pd.notna(filed) and pd.notna(traded):
            expected_delay = float((filed.normalize() - traded.normalize()).days)
            if not _close(row.get("disclosure_delay_days"), expected_delay, 0):
                _issue(issues, row, source=source, check="disclosure_delay_days",
                       actual=row.get("disclosure_delay_days"), expected=expected_delay,
                       detail="Disclosure delay must equal filing date minus trade date.")
            if expected_delay < 0:
                _issue(issues, row, source=source, check="negative_disclosure_delay",
                       actual=expected_delay, expected=">= 0",
                       detail="Trade date follows filing date; source chronology requires resolution.")
        if pd.notna(filed) and str(row.get("filed_month")) != str(filed.month):
            _issue(issues, row, source=source, check="filed_month", actual=row.get("filed_month"),
                   expected=str(filed.month), detail="Month category must derive from filing date.")

        for column in count_cols:
            value = pd.to_numeric(pd.Series([row.get(column)]), errors="coerce").iloc[0]
            if pd.isna(value) or value < 0 or not float(value).is_integer():
                _issue(issues, row, source=source, check=column, actual=row.get(column),
                       expected="non-negative integer", detail="Count feature has an invalid domain.")

        match_count = int(row.get("committee_sector_match_count") or 0)
        expected_has = int(match_count > 0)
        if row.get("has_committee_sector_match") != expected_has:
            _issue(issues, row, source=source, check="has_committee_sector_match",
                   actual=row.get("has_committee_sector_match"), expected=expected_has,
                   detail="Binary committee flag must equal match_count > 0.")
        expected_level = "none" if match_count == 0 else ("partial" if match_count == 1 else "strong")
        if row.get("committee_sector_match_level") != expected_level:
            _issue(issues, row, source=source, check="committee_sector_match_level",
                   actual=row.get("committee_sector_match_level"), expected=expected_level,
                   detail="Committee match level must be none/partial/strong for 0/1/2+ matches.")

        for suffix in ("disclosure", "trade"):
            count = int(row.get(f"politician_prior_known_trades_{suffix}") or 0)
            score = row.get(f"politician_skill_score_{suffix}")
            win_rate = row.get(f"politician_prior_win_rate_{suffix}")
            if count == 0:
                expected_score = POLITICIAN_SKILL_NEUTRAL_RATE
            elif pd.notna(win_rate):
                expected_score = (
                    float(win_rate) * count
                    + POLITICIAN_SKILL_NEUTRAL_RATE * POLITICIAN_SKILL_SHRINKAGE
                ) / (count + POLITICIAN_SKILL_SHRINKAGE)
            else:
                expected_score = None
            if expected_score is not None and not _close(score, expected_score, RETURN_TOLERANCE):
                _issue(issues, row, source=source, check=f"politician_skill_score_{suffix}",
                       actual=score, expected=expected_score,
                       detail="Skill score disagrees with count, win rate, neutral prior, and k=10 shrinkage.")

        for column in ("vix_trade_level", "vix_disclosure_level"):
            value = pd.to_numeric(pd.Series([row.get(column)]), errors="coerce").iloc[0]
            if pd.notna(value) and value <= 0:
                _issue(issues, row, source=source, check=column, actual=value, expected="> 0",
                       detail="VIX level must be positive when available.")

    return issues_frame(issues)


def _is_null(value: object) -> bool:
    return value is None or (isinstance(value, float) and pd.isna(value)) or (
        isinstance(value, str) and value.strip() == ""
    )


def _not_null_number(value: object) -> bool:
    return pd.notna(pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0])


def audit_unresolved_rows(events: pd.DataFrame, *, source: str) -> pd.DataFrame:
    """Validate every UNRESOLVED (unlabeled) row and its ``missing_reason``.

    Requirements enforced:
    - an unlabeled row records a documented ``missing_reason``;
    - ``negative_disclosure_delay`` is stamped only when filing precedes trade;
    - unavailable derived fields stay null: the SPY-excess label/return are null
      on any unlabeled row; when no stock target is available the stock-side
      return/close/momentum fields are null; when the reason is benchmark-related
      the benchmark closes/return are null.
    """
    issues: list[IntegrityIssue] = []
    if "missing_reason" not in events.columns or "label_excess_20d" not in events.columns:
        return issues_frame(issues)

    stock_side_cols = (
        "forward_return_20d", "entry_close", "exit_close", "label_return_20d",
        "pre_5d_return", "pre_20d_return", "excess_mom_5d", "excess_mom_20d",
        "excess_mom_60d", "excess_mom_120d", "momentum_score",
    )
    benchmark_cols = ("benchmark_return_20d", "benchmark_entry_close", "benchmark_exit_close")

    for _, row in events.iterrows():
        label = pd.to_numeric(pd.Series([row.get("label_excess_20d")]), errors="coerce").iloc[0]
        if pd.notna(label):
            continue  # labeled rows are checked by audit_event_rows

        reason = row.get("missing_reason")
        reason = None if _is_null(reason) else str(reason)
        if reason is None:
            _issue(issues, row, source=source, check="missing_reason_absent", actual=None,
                   expected="a documented missing_reason",
                   detail="An unlabeled row must record why it is unresolved.")
        elif reason not in ALLOWED_MISSING_REASONS:
            _issue(issues, row, source=source, check="unknown_missing_reason", actual=reason,
                   expected="a builder-documented reason",
                   detail="Unresolved reason is outside the allowed builder vocabulary.")

        traded = pd.to_datetime(row.get("traded_date"), errors="coerce")
        filed = pd.to_datetime(row.get("filed_date"), errors="coerce")
        if reason == "negative_disclosure_delay":
            inverted = pd.notna(traded) and pd.notna(filed) and filed.normalize() < traded.normalize()
            if not inverted:
                _issue(issues, row, source=source, check="missing_reason_mismatch",
                       actual="negative_disclosure_delay", expected="filed_date < traded_date",
                       detail="negative_disclosure_delay recorded without a real chronology inversion.")

        for col in ("excess_return_20d", "label_excess_20d"):
            if col in row.index and _not_null_number(row.get(col)):
                _issue(issues, row, source=source, check="unresolved_field_not_null", actual=(col, row.get(col)),
                       expected="null", detail=f"{col} must be null on an unresolved row.")

        if int(pd.to_numeric(pd.Series([row.get("price_target_available")]), errors="coerce").fillna(0).iloc[0]) == 0:
            for col in stock_side_cols:
                if col in row.index and _not_null_number(row.get(col)):
                    _issue(issues, row, source=source, check="unresolved_field_not_null", actual=(col, row.get(col)),
                           expected="null", detail=f"{col} must be null when no stock target is available.")

        if reason in _BENCHMARK_MISSING_REASONS:
            for col in benchmark_cols:
                if col in row.index and _not_null_number(row.get(col)):
                    _issue(issues, row, source=source, check="unresolved_field_not_null", actual=(col, row.get(col)),
                           expected="null", detail=f"{col} must be null when the benchmark window is unavailable.")

    return issues_frame(issues)


def _indep_skill_score(wins: float, count: int) -> float:
    """Independent re-derivation of the shrunk win rate (k=10, neutral 0.5)."""
    return (wins + POLITICIAN_SKILL_NEUTRAL_RATE * POLITICIAN_SKILL_SHRINKAGE) / (
        count + POLITICIAN_SKILL_SHRINKAGE
    )


def audit_point_in_time_features(frame: pd.DataFrame, *, source: str = "combined") -> pd.DataFrame:
    """Independently recompute the point-in-time history features and compare.

    This is a SECOND, deliberately naive implementation of the documented rules
    (not the vectorized ``ml_core.point_in_time`` production path), so a bug or a
    stale placeholder in the stored values surfaces as a disagreement:

    - ``politician_prior_known_trades_{disclosure,trade}`` and the shrunk
      ``politician_skill_score_{disclosure,trade}`` are recomputed EXACTLY: the
      pool is the labeled rows of the same normalized-identity politician; a
      disclosure-side prior needs filing AND 20-session exit before the current
      filing; the trade-side prior additionally needs its trade date before the
      current trade date. Grouping reuses the identity key only.
    ``ticker_prior_trades_1y`` is verified EXACTLY by ``audit_ticker_prior_exact``
    (which needs the full event-table universe), not here.
    """
    issues: list[IntegrityIssue] = []
    required = {
        "name", "filed_date", "traded_date", "exit_date", "label_excess_20d",
        "excess_return_20d", "ticker_normalized",
        "politician_prior_known_trades_disclosure", "politician_prior_known_trades_trade",
        "politician_skill_score_disclosure", "politician_skill_score_trade",
    }
    if not required.issubset(frame.columns):
        return issues_frame(issues)

    n = len(frame)
    positions = list(range(n))
    rows = list(frame.index)
    filed = pd.to_datetime(frame["filed_date"], errors="coerce").dt.normalize().to_numpy()
    traded = pd.to_datetime(frame["traded_date"], errors="coerce").dt.normalize().to_numpy()
    exit_ = pd.to_datetime(frame["exit_date"], errors="coerce").dt.normalize().to_numpy()
    label = pd.to_numeric(frame["label_excess_20d"], errors="coerce")
    excess = pd.to_numeric(frame["excess_return_20d"], errors="coerce")
    labeled = (label.notna() & excess.notna()
               & pd.notna(filed) & pd.notna(exit_)).to_numpy()
    lab_val = label.to_numpy(dtype=float)
    keys = frame["name"].map(politician_name_key).to_numpy(dtype=object)

    exp_cnt_d = np.zeros(n, dtype=int)
    exp_cnt_t = np.zeros(n, dtype=int)
    exp_score_d = np.full(n, POLITICIAN_SKILL_NEUTRAL_RATE)
    exp_score_t = np.full(n, POLITICIAN_SKILL_NEUTRAL_RATE)

    groups: dict[object, list[int]] = {}
    for p in positions:
        k = keys[p]
        if k is None or (isinstance(k, float) and pd.isna(k)):
            continue
        groups.setdefault(k, []).append(p)

    for members in groups.values():
        pool = [p for p in members if labeled[p]]
        if not pool:
            continue
        pf = filed[pool]
        pex = exit_[pool]
        ptr = traded[pool]
        plab = lab_val[pool]
        for p in members:
            cf = filed[p]
            if np.isnat(cf):
                continue
            disc = (pf < cf) & (pex < cf)
            cd = int(disc.sum())
            exp_cnt_d[p] = cd
            if cd:
                exp_score_d[p] = _indep_skill_score(float(plab[disc].sum()), cd)
            ct_ref = traded[p]
            if np.isnat(ct_ref):
                continue
            trade = disc & (ptr < ct_ref)
            ct = int(trade.sum())
            exp_cnt_t[p] = ct
            if ct:
                exp_score_t[p] = _indep_skill_score(float(plab[trade].sum()), ct)

    store_cd = pd.to_numeric(frame["politician_prior_known_trades_disclosure"], errors="coerce").to_numpy()
    store_ct = pd.to_numeric(frame["politician_prior_known_trades_trade"], errors="coerce").to_numpy()
    store_sd = pd.to_numeric(frame["politician_skill_score_disclosure"], errors="coerce").to_numpy()
    store_st = pd.to_numeric(frame["politician_skill_score_trade"], errors="coerce").to_numpy()

    for p in positions:
        row = frame.loc[rows[p]]
        if store_cd[p] != exp_cnt_d[p]:
            _issue(issues, row, source=source, check="politician_prior_known_trades_disclosure_recompute",
                   actual=store_cd[p], expected=int(exp_cnt_d[p]),
                   detail="Stored disclosure-side prior-trade count does not match independent recomputation.")
        if store_ct[p] != exp_cnt_t[p]:
            _issue(issues, row, source=source, check="politician_prior_known_trades_trade_recompute",
                   actual=store_ct[p], expected=int(exp_cnt_t[p]),
                   detail="Stored trade-side prior-trade count does not match independent recomputation.")
        if not _close(store_sd[p], exp_score_d[p], RETURN_TOLERANCE):
            _issue(issues, row, source=source, check="politician_skill_score_disclosure_recompute",
                   actual=store_sd[p], expected=float(exp_score_d[p]),
                   detail="Stored disclosure-side skill score does not match independent recomputation.")
        if not _close(store_st[p], exp_score_t[p], RETURN_TOLERANCE):
            _issue(issues, row, source=source, check="politician_skill_score_trade_recompute",
                   actual=store_st[p], expected=float(exp_score_t[p]),
                   detail="Stored trade-side skill score does not match independent recomputation.")

    return issues_frame(issues)


def audit_ticker_prior_exact(
    modeled: pd.DataFrame,
    universe: pd.DataFrame,
    *,
    source: str = "combined",
    window_days: int = 365,
) -> pd.DataFrame:
    """Verify ``ticker_prior_trades_1y`` EXACTLY against the full event universe.

    ``universe`` is EVERY event-table row (labeled and unlabeled) inside the
    production source boundaries -- columns ``ticker_normalized`` and
    ``filed_date`` -- i.e. the same set ``ml_core.point_in_time`` counts against.
    For each modeled row the expected value is the number of universe filings of
    the SAME ticker in ``[filed - window_days, filed)`` (strictly before the
    current filing, so same-day filings are excluded). This is a naive
    re-derivation, independent of the vectorized production path.
    """
    issues: list[IntegrityIssue] = []
    if "ticker_prior_trades_1y" not in modeled.columns:
        return issues_frame(issues)
    uni = pd.DataFrame(
        {
            "ticker": universe["ticker_normalized"].to_numpy(),
            "filed": pd.to_datetime(universe["filed_date"], errors="coerce").dt.normalize().to_numpy(),
        }
    ).dropna(subset=["filed"])
    sorted_dates = {t: np.sort(g["filed"].to_numpy()) for t, g in uni.groupby("ticker", sort=False)}
    window = np.timedelta64(window_days, "D")

    cur_ticker = modeled["ticker_normalized"].to_numpy()
    cur_filed = pd.to_datetime(modeled["filed_date"], errors="coerce").dt.normalize().to_numpy()
    stored = pd.to_numeric(modeled["ticker_prior_trades_1y"], errors="coerce").to_numpy()
    idxs = list(modeled.index)
    for i in range(len(modeled)):
        f = cur_filed[i]
        if np.isnat(f):
            continue
        arr = sorted_dates.get(cur_ticker[i])
        expected = 0 if arr is None else int(
            np.searchsorted(arr, f, side="left") - np.searchsorted(arr, f - window, side="left")
        )
        if pd.isna(stored[i]) or int(stored[i]) != expected:
            _issue(issues, modeled.loc[idxs[i]], source=source, check="ticker_prior_trades_1y_recompute",
                   actual=None if pd.isna(stored[i]) else int(stored[i]), expected=expected,
                   detail="Stored ticker-prior 1y count does not match the exact full-universe recomputation.")
    return issues_frame(issues)


def _cotrade_universe(frame: pd.DataFrame) -> dict[object, dict[str, np.ndarray]]:
    """Map ticker -> per-ticker (traded, filed, name_key) arrays. Identity uses
    ``politician_name_key`` so the same person is one identity across sources."""
    tick = frame["ticker_normalized"].to_numpy()
    traded = pd.to_datetime(frame["traded_date"], errors="coerce").dt.normalize().to_numpy()
    filed = pd.to_datetime(frame["filed_date"], errors="coerce").dt.normalize().to_numpy()
    key = frame["name"].map(politician_name_key).to_numpy(dtype=object)
    groups: dict[object, list[int]] = {}
    for i in range(len(frame)):
        groups.setdefault(tick[i], []).append(i)
    return {
        t: {"traded": traded[m], "filed": filed[m], "key": key[m]}
        for t, members in groups.items()
        for m in [np.array(members)]
    }


def _cotrade_count(ticker, traded, filed, key, uni, window) -> int:
    """Distinct OTHER politician identities who traded the same ticker within
    +/- ``window`` of ``traded`` and whose filing STRICTLY precedes ``filed``
    (public-known; a same-day filing does not count)."""
    if ticker is None or pd.isna(traded) or pd.isna(filed) or key is None or (
        isinstance(key, float) and pd.isna(key)
    ):
        return 0
    grp = uni.get(ticker)
    if grp is None:
        return 0
    ot, of, ok = grp["traded"], grp["filed"], grp["key"]
    mask = (ot >= traded - window) & (ot <= traded + window) & (of < filed) & (ok != key)
    if not mask.any():
        return 0
    return int(len({
        k for k in ok[mask].tolist()
        if k is not None and not (isinstance(k, float) and pd.isna(k))
    }))


def audit_co_trade_counts(
    modeled: pd.DataFrame,
    universe: pd.DataFrame,
    *,
    source: str = "combined",
    window_days: int = 5,
) -> pd.DataFrame:
    """Verify ``co_trade_count_5d_public_known`` against the UNIFIED definition.

    Independent (naive) re-derivation of the same rule the combined enrichment
    uses: for each modeled row, count the distinct OTHER politician identities
    (``politician_name_key``) who traded the same ticker within +/- ``window_days``
    and whose filing strictly precedes this row's filing. ``universe`` is the
    single cross-chamber, cross-source disclosure pool
    (``ml_core.datasets.build_cotrade_universe``); there is no per-chamber or
    per-source partition, so the count is consistent across the House/Senate and
    2023/2024 boundaries.
    """
    issues: list[IntegrityIssue] = []
    if "co_trade_count_5d_public_known" not in modeled.columns:
        return issues_frame(issues)
    window = np.timedelta64(window_days, "D")
    uni = _cotrade_universe(universe)
    tick = modeled["ticker_normalized"].to_numpy()
    traded = pd.to_datetime(modeled["traded_date"], errors="coerce").dt.normalize().to_numpy()
    filed = pd.to_datetime(modeled["filed_date"], errors="coerce").dt.normalize().to_numpy()
    key = modeled["name"].map(politician_name_key).to_numpy(dtype=object)
    stored = pd.to_numeric(modeled["co_trade_count_5d_public_known"], errors="coerce").to_numpy()
    idxs = list(modeled.index)
    for i in range(len(modeled)):
        expected = _cotrade_count(tick[i], traded[i], filed[i], key[i], uni, window)
        if pd.isna(stored[i]) or int(stored[i]) != expected:
            _issue(issues, modeled.loc[idxs[i]], source=source, check="co_trade_count_5d_public_known_recompute",
                   actual=None if pd.isna(stored[i]) else int(stored[i]), expected=expected,
                   detail="Stored public-known co-trade count does not match the unified cross-chamber/source recomputation.")
    return issues_frame(issues)


def _benchmark_window_status(
    dates: np.ndarray | None, filed64, holding_days: int, entry_timing: str
) -> tuple[str, object, object]:
    """Classify the benchmark entry/exit window for one filing.

    Returns ``(status, entry_ts, exit_ts)`` where status is one of ``no_series``,
    ``before_history``, ``entry_out_of_range``, ``exit_out_of_range``, ``ok``.
    """
    if dates is None or len(dates) == 0 or filed64 is None:
        return ("no_series", None, None)
    if filed64 < dates[0]:
        return ("before_history", None, None)
    side = "left" if entry_timing == "same_close" else "right"
    entry_idx = int(np.searchsorted(dates, filed64, side=side))
    if entry_idx >= len(dates):
        return ("entry_out_of_range", None, None)
    exit_idx = entry_idx + holding_days
    if exit_idx >= len(dates):
        return ("exit_out_of_range", None, None)
    return ("ok", pd.Timestamp(dates[entry_idx]), pd.Timestamp(dates[exit_idx]))


def _expected_missing_reason(
    row: pd.Series, *, source: str, maps: dict, date_sets: dict, bench_dates, holding_days: int, entry_timing: str
) -> str | None:
    """The first failing builder condition for a row, or None if it reproduces.

    Encodes each builder's decision ORDER exactly (they differ: live checks
    price history before the benchmark window and collapses benchmark failures to
    ``missing_benchmark``; historical checks the benchmark window first and
    distinguishes ``missing_benchmark_entry`` / ``missing_benchmark_exit``).
    """
    ticker = row.get("ticker_normalized")
    ticker = None if _is_null(ticker) else str(ticker)
    filed = pd.to_datetime(row.get("filed_date"), errors="coerce")
    traded = pd.to_datetime(row.get("traded_date"), errors="coerce")
    filed64 = filed.normalize().to_datetime64() if pd.notna(filed) else None
    has_history = ticker is not None and ticker in maps and not maps[ticker].empty
    stat, entry_ts, exit_ts = _benchmark_window_status(bench_dates, filed64, holding_days, entry_timing)
    inverted = pd.notna(traded) and pd.notna(filed) and filed.normalize() < traded.normalize()

    def stock_has(ts) -> bool:
        return ticker in date_sets and pd.Timestamp(ts).normalize() in date_sets[ticker]

    if source == "live":
        if _is_null(row.get("security_id")):
            return "missing_security_id"
        if not has_history:
            return "missing_price_history"
        if pd.isna(filed):
            return "missing_entry_price"
        if inverted:
            return "negative_disclosure_delay"
        if stat == "before_history":
            return "benchmark_history_starts_after_filing"
        if stat in ("no_series", "entry_out_of_range", "exit_out_of_range"):
            return "missing_benchmark"
        if not stock_has(entry_ts):
            return "missing_exact_entry_session"
        if not stock_has(exit_ts):
            return "missing_exact_exit_session"
        return None

    # historical
    if pd.isna(filed):
        return "missing_filed_date"
    if ticker is None:
        return "missing_ticker"
    if inverted:
        return "negative_disclosure_delay"
    if stat == "no_series":
        return "missing_benchmark_history"
    if stat == "before_history":
        return "benchmark_history_starts_after_filing"
    if stat == "entry_out_of_range":
        return "missing_benchmark_entry"
    if stat == "exit_out_of_range":
        return "missing_benchmark_exit"
    if not has_history:
        return "missing_price_history"
    if not stock_has(entry_ts):
        return "missing_exact_entry_session"
    if not stock_has(exit_ts):
        return "missing_exact_exit_session"
    return None


def audit_missing_reason_precedence(
    events: pd.DataFrame,
    prices: pd.DataFrame,
    *,
    source: str,
    benchmark_ticker: str = "SPY",
    holding_days: int = 20,
    entry_timing: str = "same_close",
) -> pd.DataFrame:
    """Prove each unresolved row's ``missing_reason`` against its real condition.

    For every unlabeled row, re-derive the FIRST failing builder condition from
    the source row and the daily closes, then require the stored ``missing_reason``
    to equal it. This validates both the condition (e.g. a missing exact stock
    session really is missing) and the precedence when several problems apply.
    """
    issues: list[IntegrityIssue] = []
    if "missing_reason" not in events.columns or "label_excess_20d" not in events.columns:
        return issues_frame(issues)
    maps = _price_maps(prices)
    benchmark = maps.get(benchmark_ticker.upper())
    bench_dates = (None if benchmark is None or benchmark.empty
                   else benchmark["date"].to_numpy(dtype="datetime64[ns]"))
    date_sets = {t: set(pd.to_datetime(g["date"]).dt.normalize()) for t, g in maps.items()}

    for _, row in events.iterrows():
        label = pd.to_numeric(pd.Series([row.get("label_excess_20d")]), errors="coerce").iloc[0]
        if pd.notna(label):
            continue
        stored = row.get("missing_reason")
        stored = None if _is_null(stored) else str(stored)
        expected = _expected_missing_reason(
            row, source=source, maps=maps, date_sets=date_sets,
            bench_dates=bench_dates, holding_days=holding_days, entry_timing=entry_timing,
        )
        if expected is None:
            if stored is not None:
                _issue(issues, row, source=source, check="missing_reason_unjustified", actual=stored,
                       expected="labeled/complete row",
                       detail="No source or price condition justifies this missing_reason; the row reproduces.")
            continue
        if stored != expected:
            _issue(issues, row, source=source, check="missing_reason_condition", actual=stored, expected=expected,
                   detail="Stored missing_reason is not the first failing builder condition for this row.")
    return issues_frame(issues)


def assert_no_integrity_errors(issues: pd.DataFrame, *, context: str) -> None:
    errors = issues[issues["severity"].eq("error")] if not issues.empty else issues
    if errors.empty:
        return
    counts = errors["check"].value_counts().to_dict()
    raise ValueError(f"{context} failed integrity validation: {len(errors)} errors; {counts}")
