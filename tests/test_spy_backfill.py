"""DB-free / network-free tests for the SPY benchmark backfill safety logic."""
from congress_ptr.spy_backfill_core import (
    PriceRow,
    coverage_report,
    decide_fail_closed,
    expected_weekday_sessions,
    find_invalid_prices,
    is_idempotent_noop,
    partition_new_rows,
    validate_overlap,
)


def _row(d: str, close: float | None, source: str = "yahoo") -> PriceRow:
    return PriceRow(date=d, open=close, high=close, low=close, close=close, volume=1, source=source)


# --- overlap validation -----------------------------------------------------

def test_overlap_within_tolerance_passes():
    existing = {"2016-09-06": 219.03, "2016-09-07": 219.01}
    fetched = {"2016-09-06": 219.05, "2016-09-07": 219.00}  # ~0.01% off
    rep = validate_overlap(existing, fetched, tolerance=0.005)
    assert rep.ok
    assert rep.common_count == 2
    assert rep.max_rel_diff < 0.005


def test_overlap_beyond_tolerance_fails_closed():
    # An adjusted-vs-unadjusted mismatch shows up as a large systematic gap.
    existing = {"2016-09-06": 219.03, "2016-09-07": 219.01}
    fetched = {"2016-09-06": 200.00, "2016-09-07": 199.50}
    rep = validate_overlap(existing, fetched, tolerance=0.005)
    assert not rep.ok
    assert len(rep.over_tolerance) == 2


def test_overlap_none_close_is_failure():
    rep = validate_overlap({"2016-09-06": 219.0}, {"2016-09-06": None}, tolerance=0.01)
    assert not rep.ok


def test_no_overlap_requires_overlap_by_default():
    rep = validate_overlap({"2016-09-06": 219.0}, {"2014-01-02": 180.0}, tolerance=0.01)
    assert not rep.ok  # fail-closed: cannot validate convention
    rep2 = validate_overlap({}, {"2014-01-02": 180.0}, tolerance=0.01, require_overlap=False)
    assert rep2.ok  # explicitly allowed when there are no existing rows


# --- duplicate / partition --------------------------------------------------

def test_partition_excludes_existing_and_internal_duplicates():
    existing_dates = {"2016-09-06"}
    fetched = [
        _row("2014-01-02", 180.0),
        _row("2016-09-06", 219.0),   # already exists -> duplicate
        _row("2014-01-02", 180.5),   # repeated within fetch -> duplicate
        _row("2014-01-03", 181.0),
    ]
    new, dups = partition_new_rows(existing_dates, fetched)
    assert [r.date for r in new] == ["2014-01-02", "2014-01-03"]
    assert {r.date for r in dups} == {"2016-09-06", "2014-01-02"}
    assert len(dups) == 2


# --- invalid prices ---------------------------------------------------------

def test_find_invalid_prices_flags_none_and_nonpositive():
    rows = [_row("2014-01-02", 180.0), _row("2014-01-03", 0.0), _row("2014-01-06", None)]
    bad = find_invalid_prices(rows)
    assert {r.date for r in bad} == {"2014-01-03", "2014-01-06"}


# --- coverage ---------------------------------------------------------------

def test_expected_weekday_sessions_excludes_weekends():
    # 2014-01-02 (Thu) .. 2014-01-08 (Wed): weekdays Thu,Fri,Mon,Tue,Wed = 5.
    assert expected_weekday_sessions("2014-01-02", "2014-01-08") == 5


def test_coverage_report_counts_and_bounds():
    rows = [_row("2014-01-02", 180.0), _row("2014-01-03", 181.0), _row("2014-01-06", 182.0)]
    cov = coverage_report(rows)
    assert cov["count"] == 3
    assert cov["min_date"] == "2014-01-02"
    assert cov["max_date"] == "2014-01-06"
    assert cov["weekday_gap_upper_bound"] == 0


# --- fail-closed decision ---------------------------------------------------

def test_decide_proceeds_when_clean():
    existing = {"2016-09-06": 219.03}
    fetched = {"2016-09-06": 219.04}
    overlap = validate_overlap(existing, fetched, tolerance=0.005)
    new_rows = [_row("2014-01-02", 180.0)]
    decision = decide_fail_closed(overlap, find_invalid_prices(new_rows), new_rows)
    assert decision.proceed
    assert decision.reasons == ()


def test_decide_aborts_on_bad_overlap_or_invalid_or_empty():
    bad_overlap = validate_overlap({"d": 100.0}, {"d": 50.0}, tolerance=0.005)
    assert not decide_fail_closed(bad_overlap, [], [_row("x", 1.0)]).proceed

    good_overlap = validate_overlap({"d": 100.0}, {"d": 100.0}, tolerance=0.005)
    invalid = [_row("2014-01-02", 0.0)]
    assert not decide_fail_closed(good_overlap, invalid, invalid).proceed

    assert not decide_fail_closed(good_overlap, [], []).proceed  # nothing to insert


def test_idempotent_noop_distinguished_from_failure():
    good = validate_overlap({"d": 100.0}, {"d": 100.0}, tolerance=0.005)
    bad = validate_overlap({"d": 100.0}, {"d": 50.0}, tolerance=0.005)
    # Nothing to insert but everything validated -> idempotent success (re-run safe).
    assert is_idempotent_noop(good, [], [])
    # A real validation failure is NOT a no-op even with no new rows.
    assert not is_idempotent_noop(bad, [], [])
    # Having rows to insert is not a no-op.
    assert not is_idempotent_noop(good, [], [_row("2014-01-02", 180.0)])
