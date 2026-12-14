"""Tests for the capacity-aware intent simulator (cost/capacity sweep core)."""
import numpy as np
import pandas as pd
import pytest

from ml_core.portfolio import (
    build_orders,
    run_equity_simulation,
    simulate_orders_with_capacity,
    spy_trade_matched_return,
)


def _setup(n_days=40, capital=1000.0):
    cal = pd.DatetimeIndex(pd.bdate_range("2022-01-03", periods=n_days))
    key_a, key_b = ("historical", "AAA"), ("historical", "BBB")
    lookup = {
        key_a: pd.Series(np.linspace(100.0, 120.0, n_days), index=cal),
        key_b: pd.Series(np.linspace(50.0, 60.0, n_days), index=cal),
    }
    entry = cal[0] - pd.Timedelta(days=1)
    intents = pd.DataFrame(
        [
            {"entry_date": entry, "score": 0.9, "notional": 1000.0, "price_key": key_a,
             "source_purchase_id": 1, "ticker_normalized": "AAA"},
            {"entry_date": entry, "score": 0.8, "notional": 1000.0, "price_key": key_b,
             "source_purchase_id": 2, "ticker_normalized": "BBB"},
        ]
    )
    return intents, lookup, cal


def test_baseline_matches_run_equity_simulation():
    intents, lookup, cal = _setup()
    orders = build_orders(
        selected=intents, price_lookup=lookup, q95=0.99, p90_notional=1000.0, p95_notional=2000.0
    )
    # Capital covers one order incl. costs but not two.
    eq_old, filled_old, skipped_old, _ = run_equity_simulation(orders, lookup, cal, capital=1100.0, cost_bps=5.0)
    eq_new, stats, _ = simulate_orders_with_capacity(
        intents, lookup, cal, capital=1100.0, cost_bps=5.0, capacity_mode="baseline"
    )
    # Same fills/drops (only the higher-score AAA affordable) and same equity path.
    assert stats["filled"] == filled_old == 1
    assert stats["dropped_cash"] == skipped_old == 1
    pd.testing.assert_series_equal(eq_old["equity"], eq_new["equity"], check_names=False)


@pytest.mark.parametrize("mode", ["baseline", "queue", "queue_half", "cash_split"])
def test_fill_audit_skips_only_equity_valuation(mode):
    intents, lookup, cal = _setup(n_days=45)
    full = simulate_orders_with_capacity(intents, lookup, cal, capital=1100,
                                        cost_bps=5, flat_fee=1, capacity_mode=mode, queue_sessions=25)
    audit = simulate_orders_with_capacity(intents, lookup, cal, capital=1100,
                                         cost_bps=5, flat_fee=1, capacity_mode=mode, queue_sessions=25,
                                         record_equity=False)
    assert audit[0].empty
    assert list(audit[0]) == list(full[0])
    assert audit[1:] == full[1:]


def test_legacy_fill_audit_preserves_cash_and_identity():
    intents, lookup, cal = _setup()
    orders = build_orders(selected=intents, price_lookup=lookup, q95=.99,
                          p90_notional=1000, p95_notional=2000)
    full = run_equity_simulation(orders, lookup, cal, capital=1100, cost_bps=5)
    audit = run_equity_simulation(orders, lookup, cal, capital=1100, cost_bps=5, record_equity=False)
    assert audit[0].empty
    assert audit[1:] == full[1:]
    assert audit[3][0]["source_purchase_id"] == 1
    assert audit[3][0]["price_key"] == ("historical", "AAA")


def test_queue_fills_second_order_after_first_exits():
    # 45 sessions so the queue can reach past the first exit at session 20
    # (attempts are capped at len(series) - hold - 1 to keep the sell in-range).
    intents, lookup, cal = _setup(n_days=45)
    eq, stats, fills = simulate_orders_with_capacity(
        intents, lookup, cal, capital=1000.0, capacity_mode="queue", queue_sessions=25
    )
    assert stats["filled"] == 2
    assert stats["filled_after_queue"] == 1
    assert stats["dropped_cash"] == 0
    # The queued BBB fill happens the session AFTER AAA's exit frees cash.
    assert fills[1]["buy_date"] > fills[0]["sell_date"] or fills[1]["buy_date"] == fills[0]["sell_date"]


def test_queue_exhausts_and_drops():
    intents, lookup, cal = _setup()
    eq, stats, _ = simulate_orders_with_capacity(
        intents, lookup, cal, capital=1000.0, capacity_mode="queue", queue_sessions=3
    )
    assert stats["filled"] == 1
    assert stats["dropped_cash"] == 1  # exhausted before cash freed


def test_cash_split_partial_fill_and_minimum():
    intents, lookup, cal = _setup(capital=1200.0)
    eq, stats, fills = simulate_orders_with_capacity(
        intents, lookup, cal, capital=1200.0, capacity_mode="cash_split", min_partial_notional=50.0
    )
    # AAA fills 1000 full; BBB gets the remaining ~200 as a partial.
    assert stats["filled"] == 2
    assert stats["filled_partial"] == 1
    assert fills[1]["notional"] == pytest.approx(200.0, abs=1e-6)

    # Below the minimum, the partial is refused.
    eq2, stats2, _ = simulate_orders_with_capacity(
        intents, lookup, cal, capital=1030.0, capacity_mode="cash_split", min_partial_notional=50.0
    )
    assert stats2["filled"] == 1 and stats2["dropped_cash"] == 1


def test_queue_half_splits_freed_cash_across_crowded_queue():
    # Three same-day orders of 500 each; capital 500 -> one fills, two queue.
    # When the first exits (session 20 frees ~500+), plain queue can fill only
    # one 500-order, but queue_half fills BOTH at 250 each.
    cal = pd.DatetimeIndex(pd.bdate_range("2022-01-03", periods=50))
    keys = [("historical", t) for t in ("AAA", "BBB", "CCC")]
    lookup = {k: pd.Series(100.0 + np.arange(50) * 0.1, index=cal) for k in keys}
    entry = cal[0] - pd.Timedelta(days=1)
    intents = pd.DataFrame(
        [{"entry_date": entry, "score": 0.9 - i * 0.01, "notional": 500.0, "price_key": k,
          "source_purchase_id": i, "ticker_normalized": k[1]} for i, k in enumerate(keys)]
    )
    _, plain, _ = simulate_orders_with_capacity(
        intents, lookup, cal, capital=500.0, capacity_mode="queue", queue_sessions=25
    )
    _, halved, fills = simulate_orders_with_capacity(
        intents, lookup, cal, capital=500.0, capacity_mode="queue_half", queue_sessions=25
    )
    assert plain["filled"] == 2       # first + one queued full-size
    assert halved["filled"] == 3      # first + BOTH queued at half size
    assert halved["filled_halved"] == 2
    half_fills = [f for f in fills if f["notional"] == pytest.approx(250.0)]
    assert len(half_fills) == 2
    # Fresh same-day orders keep full size: the first fill is 500.
    assert fills[0]["notional"] == pytest.approx(500.0)


def test_calm_double_scales_quiet_days_not_busy_days():
    cal = pd.DatetimeIndex(pd.bdate_range("2022-01-03", periods=40))
    keys = [("historical", t) for t in ("AAA", "BBB", "CCC", "DDD")]
    lookup = {k: pd.Series(100.0 + np.arange(40) * 0.1, index=cal) for k in keys}
    # Busy day: three orders arrive together (>= threshold 3) -> standard size.
    # Quiet day: one order arrives alone (< 3) -> doubled.
    busy_entry = cal[0] - pd.Timedelta(days=1)
    quiet_entry = cal[9]  # activates at cal[10], alone
    intents = pd.DataFrame(
        [{"entry_date": busy_entry, "score": 0.9 - i * 0.01, "notional": 250.0, "price_key": k,
          "source_purchase_id": i, "ticker_normalized": k[1]} for i, k in enumerate(keys[:3])]
        + [{"entry_date": quiet_entry, "score": 0.5, "notional": 250.0, "price_key": keys[3],
            "source_purchase_id": 3, "ticker_normalized": "DDD"}]
    )
    _, stats, fills = simulate_orders_with_capacity(
        intents, lookup, cal, capital=5000.0, capacity_mode="baseline",
        calm_double_threshold=3, calm_multiplier=2.0,
    )
    assert stats["filled"] == 4
    assert stats["filled_scaled_up"] == 1
    by_id = {f["intent_id"]: f["notional"] for f in fills} if fills[0].get("intent_id") is not None else None
    busy_notionals = sorted(f["notional"] for f in fills[:3])
    assert busy_notionals == [250.0, 250.0, 250.0]     # busy day stays standard
    assert fills[3]["notional"] == pytest.approx(500.0)  # quiet day doubled


def test_calm_double_falls_back_to_standard_when_scaled_unaffordable():
    cal = pd.DatetimeIndex(pd.bdate_range("2022-01-03", periods=40))
    key = ("historical", "AAA")
    lookup = {key: pd.Series(np.linspace(100.0, 110.0, 40), index=cal)}
    intents = pd.DataFrame([{"entry_date": cal[0] - pd.Timedelta(days=1), "score": 0.9,
                             "notional": 250.0, "price_key": key,
                             "source_purchase_id": 1, "ticker_normalized": "AAA"}])
    # Cash covers 250 but not 500 -> quiet-day fill falls back to standard.
    _, stats, fills = simulate_orders_with_capacity(
        intents, lookup, cal, capital=300.0, capacity_mode="baseline",
        calm_double_threshold=3, calm_multiplier=2.0,
    )
    assert stats["filled"] == 1
    assert stats["filled_scaled_up"] == 0
    assert fills[0]["notional"] == pytest.approx(250.0)


def test_calm_double_disabled_by_default():
    cal = pd.DatetimeIndex(pd.bdate_range("2022-01-03", periods=40))
    key = ("historical", "AAA")
    lookup = {key: pd.Series(np.linspace(100.0, 110.0, 40), index=cal)}
    intents = pd.DataFrame([{"entry_date": cal[0] - pd.Timedelta(days=1), "score": 0.9,
                             "notional": 250.0, "price_key": key,
                             "source_purchase_id": 1, "ticker_normalized": "AAA"}])
    _, stats, fills = simulate_orders_with_capacity(intents, lookup, cal, capital=5000.0)
    assert stats["filled_scaled_up"] == 0
    assert fills[0]["notional"] == pytest.approx(250.0)


def test_idle_hold_extends_in_five_session_steps_to_maximum():
    cal = pd.DatetimeIndex(pd.bdate_range("2022-01-03", periods=80))
    key = ("historical", "AAA")
    lookup = {key: pd.Series(np.linspace(100.0, 130.0, len(cal)), index=cal)}
    intents = pd.DataFrame(
        [
            {
                "entry_date": cal[0] - pd.Timedelta(days=1),
                "score": 0.9,
                "notional": 500.0,
                "price_key": key,
            }
        ]
    )

    _, stats, fills = simulate_orders_with_capacity(
        intents,
        lookup,
        cal,
        capital=1000.0,
        capacity_mode="queue",
        queue_sessions=5,
        idle_hold_extension_sessions=5,
        idle_hold_max_sessions=50,
    )

    assert stats["hold_extensions"] == 6
    assert stats["exits_for_waiting_orders"] == 0
    assert stats["exits_at_max_hold"] == 1
    assert fills[0]["actual_hold_sessions"] == 50
    assert fills[0]["sell_date"] == cal[50]


def test_idle_hold_exits_at_checkpoint_when_retry_is_waiting():
    cal = pd.DatetimeIndex(pd.bdate_range("2022-01-03", periods=90))
    key_a = ("historical", "AAA")
    key_b = ("historical", "BBB")
    lookup = {
        key_a: pd.Series(np.linspace(100.0, 130.0, len(cal)), index=cal),
        key_b: pd.Series(np.linspace(50.0, 70.0, len(cal)), index=cal),
    }
    intents = pd.DataFrame(
        [
            {
                "entry_date": cal[0] - pd.Timedelta(days=1),
                "score": 0.9,
                "notional": 1000.0,
                "price_key": key_a,
                "intent_id": 1,
            },
            {
                # Activates at session 22, then waits until the session 25
                # review releases the capital.
                "entry_date": cal[21],
                "score": 0.8,
                "notional": 1000.0,
                "price_key": key_b,
                "intent_id": 2,
            },
        ]
    )

    _, stats, fills = simulate_orders_with_capacity(
        intents,
        lookup,
        cal,
        capital=1000.0,
        capacity_mode="queue",
        queue_sessions=5,
        idle_hold_extension_sessions=5,
        idle_hold_max_sessions=50,
    )

    by_id = {fill["intent_id"]: fill for fill in fills}
    assert by_id[1]["actual_hold_sessions"] == 25
    assert by_id[1]["sell_date"] == cal[25]
    assert by_id[2]["buy_date"] == cal[25]
    assert stats["exits_for_waiting_orders"] == 1
    assert stats["filled_after_queue"] == 1


def test_idle_hold_configuration_is_explicit_and_divisible():
    intents, lookup, cal = _setup()
    with pytest.raises(ValueError, match="required"):
        simulate_orders_with_capacity(
            intents,
            lookup,
            cal,
            capital=1000.0,
            idle_hold_extension_sessions=5,
        )
    with pytest.raises(ValueError, match="divisible"):
        simulate_orders_with_capacity(
            intents,
            lookup,
            cal,
            capital=1000.0,
            idle_hold_extension_sessions=7,
            idle_hold_max_sessions=50,
        )
    with pytest.raises(ValueError, match="requires"):
        simulate_orders_with_capacity(
            intents,
            lookup,
            cal,
            capital=1000.0,
            idle_hold_max_sessions=50,
        )


def test_intent_id_passthrough_maps_fills_to_intents():
    intents, lookup, cal = _setup()
    intents = intents.copy()
    intents["intent_id"] = [10, 20]
    _, stats, fills = simulate_orders_with_capacity(
        intents, lookup, cal, capital=1000.0, capacity_mode="baseline"
    )
    assert stats["filled"] == 1
    assert fills[0]["intent_id"] == 10          # the higher-score AAA intent
    # Without the column, fills carry None (backward compatible).
    _, _, fills2 = simulate_orders_with_capacity(
        intents.drop(columns=["intent_id"]), lookup, cal, capital=1000.0, capacity_mode="baseline"
    )
    assert fills2[0]["intent_id"] is None


def test_flat_fee_reduces_equity_and_mirrors_on_spy():
    intents, lookup, cal = _setup()
    eq0, _, fills0 = simulate_orders_with_capacity(
        intents.head(1), lookup, cal, capital=2000.0, flat_fee=0.0
    )
    eq1, _, _ = simulate_orders_with_capacity(
        intents.head(1), lookup, cal, capital=2000.0, flat_fee=1.0
    )
    assert eq1["equity"].iloc[-1] == pytest.approx(eq0["equity"].iloc[-1] - 2.0)  # one fee per side

    spy = pd.Series(np.linspace(400.0, 420.0, len(cal)), index=cal)
    r0, _ = spy_trade_matched_return(spy=spy, filled_orders=fills0, capital=2000.0)
    r1, _ = spy_trade_matched_return(spy=spy, filled_orders=fills0, capital=2000.0, flat_fee=1.0)
    assert r1 == pytest.approx(r0 - 2.0 / 2000.0)
