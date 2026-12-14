"""Pure, DB-free, network-free logic for the SPY benchmark backfill.

Separated from the CLI so the safety-critical decisions -- overlap validation
against existing rows, duplicate exclusion, invalid-price detection, coverage
accounting, and the fail-closed decision -- can be unit tested without a
database or a network round-trip.

Price convention (must match the existing rows this backfill extends): Yahoo
Finance daily bars, ``auto_adjust=False`` -> unadjusted ``Close``, stored with
``source="yahoo"``. Mixing an adjusted series (or a different provider) would
create a benchmark discontinuity, which is exactly what overlap validation is
here to catch.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta

ISO = "%Y-%m-%d"


@dataclass(frozen=True)
class PriceRow:
    """One daily bar. ``date`` is an ISO ``YYYY-MM-DD`` string."""

    date: str
    open: float | None
    high: float | None
    low: float | None
    close: float | None
    volume: int | None
    source: str


def _rel_diff(new: float, old: float) -> float:
    """Relative difference against the existing (old) value."""
    denom = max(abs(old), 1e-9)
    return abs(new - old) / denom


@dataclass(frozen=True)
class OverlapReport:
    common_count: int
    max_rel_diff: float
    mean_rel_diff: float
    over_tolerance: tuple[tuple[str, float | None, float | None, float], ...]
    ok: bool
    reason: str


def validate_overlap(
    existing_close: dict[str, float | None],
    fetched_close: dict[str, float | None],
    *,
    tolerance: float,
    require_overlap: bool = True,
) -> OverlapReport:
    """Compare fetched vs existing closes on shared dates.

    ``ok`` is True only when every shared date agrees within ``tolerance``
    (relative). A missing/None close on either side on a shared date is an
    automatic failure (infinite diff). When there is no shared date, ``ok``
    follows ``require_overlap`` (fail-closed by default: we refuse to backfill
    against an unvalidated convention).
    """
    common = sorted(set(existing_close) & set(fetched_close))
    if not common:
        ok = not require_overlap
        reason = (
            "no overlapping dates to validate the price convention"
            if require_overlap
            else "no overlap (validation not required; no existing rows)"
        )
        return OverlapReport(0, float("inf"), float("inf"), (), ok, reason)

    diffs: list[float] = []
    over: list[tuple[str, float | None, float | None, float]] = []
    for d in common:
        e = existing_close[d]
        f = fetched_close[d]
        if e is None or f is None:
            over.append((d, e, f, float("inf")))
            continue
        rel = _rel_diff(f, e)
        diffs.append(rel)
        if rel > tolerance:
            over.append((d, e, f, rel))

    max_rel = max(diffs) if diffs else float("inf")
    mean_rel = (sum(diffs) / len(diffs)) if diffs else float("inf")
    ok = len(over) == 0
    reason = (
        "all overlapping closes within tolerance"
        if ok
        else f"{len(over)} of {len(common)} overlapping dates exceed tolerance {tolerance}"
    )
    return OverlapReport(len(common), max_rel, mean_rel, tuple(over), ok, reason)


def partition_new_rows(
    existing_dates: set[str],
    fetched: list[PriceRow],
) -> tuple[list[PriceRow], list[PriceRow]]:
    """Split fetched rows into (new, duplicate).

    A row is a duplicate if its date already exists in the target table OR if
    an earlier fetched row already claimed that date (fetch-internal dedupe).
    New rows preserve fetch order and never collide on date, so a plain
    ``INSERT ... ON CONFLICT DO NOTHING`` cannot silently overwrite existing
    rows.
    """
    new: list[PriceRow] = []
    duplicates: list[PriceRow] = []
    seen: set[str] = set()
    for row in fetched:
        if row.date in existing_dates or row.date in seen:
            duplicates.append(row)
        else:
            new.append(row)
            seen.add(row.date)
    return new, duplicates


def find_invalid_prices(rows: list[PriceRow]) -> list[PriceRow]:
    """Rows with a missing or non-positive close (unusable as a benchmark)."""
    return [r for r in rows if r.close is None or r.close <= 0]


def expected_weekday_sessions(start: str, end: str) -> int:
    """Weekday count in [start, end] inclusive. Approximates trading sessions;
    market holidays are NOT excluded, so this is an upper bound on sessions."""
    d0 = datetime.strptime(start, ISO).date()
    d1 = datetime.strptime(end, ISO).date()
    if d1 < d0:
        return 0
    days = 0
    cur = d0
    one = timedelta(days=1)
    while cur <= d1:
        if cur.weekday() < 5:
            days += 1
        cur += one
    return days


def coverage_report(rows: list[PriceRow]) -> dict[str, object]:
    """Coverage summary over the priced (close-present) rows."""
    dates = sorted(r.date for r in rows if r.close is not None)
    if not dates:
        return {
            "count": 0,
            "min_date": None,
            "max_date": None,
            "expected_weekday_sessions": 0,
            "weekday_gap_upper_bound": 0,
        }
    expected = expected_weekday_sessions(dates[0], dates[-1])
    return {
        "count": len(dates),
        "min_date": dates[0],
        "max_date": dates[-1],
        "expected_weekday_sessions": expected,
        # Upper bound because holidays are counted as weekdays.
        "weekday_gap_upper_bound": max(0, expected - len(dates)),
    }


@dataclass(frozen=True)
class BackfillDecision:
    proceed: bool
    reasons: tuple[str, ...]


def decide_fail_closed(
    overlap: OverlapReport,
    invalid_new_rows: list[PriceRow],
    new_rows: list[PriceRow],
) -> BackfillDecision:
    """Fail-closed gate: proceed only if overlap validates, there are no
    invalid prices among rows we would insert, and there is something to insert.
    """
    reasons: list[str] = []
    if not overlap.ok:
        reasons.append(f"overlap validation failed: {overlap.reason}")
    if invalid_new_rows:
        reasons.append(
            f"{len(invalid_new_rows)} candidate row(s) have missing/non-positive close"
        )
    if not new_rows:
        reasons.append("no new rows to insert (target already covered)")
    return BackfillDecision(proceed=not reasons, reasons=tuple(reasons))


def is_idempotent_noop(
    overlap: OverlapReport,
    invalid_new_rows: list[PriceRow],
    new_rows: list[PriceRow],
) -> bool:
    """True when there is simply nothing to do: the overlap validated, there are
    no invalid prices, and every fetched date already exists. This is a SUCCESS
    (the target is already covered), distinct from a validation FAILURE -- so a
    re-run of an already-applied backfill is safe to treat as exit 0."""
    return overlap.ok and not invalid_new_rows and not new_rows
