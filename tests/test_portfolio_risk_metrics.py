"""Tests for portfolio risk metrics and the cost-aware equity simulation."""
import numpy as np
import pandas as pd
import pytest

import ml_core.portfolio as portfolio
from ml_core.portfolio import (
    build_orders,
    compute_risk_metrics,
    run_equity_simulation,
    spy_trade_matched_return,
)


def _equity(dates, values):
    return pd.DataFrame({"date": pd.to_datetime(dates), "equity": values})


# --- compute_risk_metrics ----------------------------------------------------

def test_max_drawdown_known_curve():
    eq = _equity(["2022-01-03", "2022-01-04", "2022-01-05", "2022-01-06"], [100, 120, 90, 150])
    m = compute_risk_metrics(eq)
    assert m["max_drawdown"] == pytest.approx(-0.25)  # 120 -> 90 is -25%


def test_monotonic_curve_has_no_drawdown():
    vals = [100 * (1.01 ** i) for i in range(30)]
    eq = _equity(pd.date_range("2022-01-03", periods=30, freq="B"), vals)
    m = compute_risk_metrics(eq)
    assert m["max_drawdown"] == pytest.approx(0.0, abs=1e-9)
    assert m["annualized_return"] > 0


def test_positive_drift_gives_positive_sharpe_and_finite_sortino():
    rng = np.random.default_rng(0)
    rets = 0.001 + 0.01 * rng.standard_normal(252)
    vals = 100 * np.cumprod(1.0 + rets)
    eq = _equity(pd.date_range("2022-01-03", periods=len(vals), freq="B"), vals)
    m = compute_risk_metrics(eq)
    assert m["annualized_volatility"] > 0
    assert m["sharpe"] > 0
    assert np.isfinite(m["sortino"])


def test_too_little_history_returns_nan():
    eq = _equity(["2022-01-03"], [100])
    m = compute_risk_metrics(eq)
    assert np.isnan(m["sharpe"]) and np.isnan(m["max_drawdown"])


def test_information_ratio_nan_when_identical_to_benchmark():
    dates = pd.date_range("2022-01-03", periods=40, freq="B")
    spy = pd.Series(100 * np.cumprod(1.0 + 0.001 * np.ones(40)), index=dates)
    eq = _equity(dates, spy.to_numpy())
    m = compute_risk_metrics(eq, benchmark_prices=spy)
    assert np.isnan(m["information_ratio"])      # zero tracking error
    assert np.isfinite(m["benchmark_max_drawdown"])
    assert np.isfinite(m["benchmark_sharpe"])


def test_sortino_downside_uses_risk_free_threshold():
    # Constant positive daily return: with rf=0 there are no downside returns
    # (Sortino NaN); with a large rf the same returns all fall below the
    # per-period target, so Sortino becomes finite and negative.
    vals = 100 * np.cumprod(np.full(40, 1.001))
    eq = _equity(pd.date_range("2022-01-03", periods=40, freq="B"), vals)
    m0 = compute_risk_metrics(eq, risk_free_rate=0.0)
    m1 = compute_risk_metrics(eq, risk_free_rate=1.0)  # ~0.4%/day > 0.1%/day
    assert np.isnan(m0["sortino"])
    assert np.isfinite(m1["sortino"]) and m1["sortino"] < 0


def test_spy_trade_matched_cost_parity():
    dates = pd.bdate_range("2022-01-03", periods=30)
    spy = pd.Series(np.linspace(400.0, 440.0, 30), index=dates)  # +10%
    orders = [{"buy_date": dates[0], "sell_date": dates[20], "notional": 1000.0}]
    r0, n0 = spy_trade_matched_return(spy=spy, filled_orders=orders, capital=1000.0)
    rc, nc = spy_trade_matched_return(spy=spy, filled_orders=orders, capital=1000.0, cost_bps=50.0)
    assert n0 == 1 and nc == 1
    ratio = float(spy.iloc[20] / spy.iloc[0])
    assert r0 == pytest.approx(ratio - 1.0)  # cost-free unchanged
    assert rc == pytest.approx(ratio * (1 - 0.005) - (1 + 0.005))  # book's cost model mirrored
    assert rc < r0


def test_build_orders_hold_days_sets_exit_and_drops_short_series():
    dates = pd.bdate_range("2022-01-03", periods=30)
    series = pd.Series(100.0 + np.arange(30), index=dates)
    lookup = {("historical", "AAA"): series}
    selected = pd.DataFrame([{
        "source_purchase_id": 1, "ticker_normalized": "AAA",
        "entry_date": dates[0] - pd.Timedelta(days=1), "score": 0.5,
    }])
    kw = dict(selected=selected, price_lookup=lookup, q95=0.9, p90_notional=100.0, p95_notional=200.0)

    o20 = build_orders(**kw)  # default hold stays 20
    assert len(o20) == 1 and o20.iloc[0]["sell_date"] == dates[20]
    assert o20.iloc[0]["sell_price"] == pytest.approx(120.0)

    o5 = build_orders(**kw, hold_days=5)
    assert o5.iloc[0]["sell_date"] == dates[5]
    assert o5.iloc[0]["sell_price"] == pytest.approx(105.0)

    o30 = build_orders(**kw, hold_days=30)  # needs 31 future sessions; only 30 exist
    assert o30.empty


def test_fixed_capital_accepts_database_date_strings(monkeypatch):
    test = pd.DataFrame(
        [
            {
                "year": 2022,
                "source_purchase_id": 1,
                "ticker_normalized": "AAA",
                "row_source": "historical",
                "entry_date": "2022-01-03",
                "exit_date": "2022-02-01",
            }
        ]
    )
    captured = {}
    monkeypatch.setattr(
        portfolio,
        "spy_monthly_dca_benchmark_for_test_year",
        lambda *_args, **_kwargs: {
            "spy_monthly_dca_return": 0.0,
            "spy_total_return": 0.0,
        },
    )

    def fake_load_prices(_db_path, **kwargs):
        captured.update(kwargs)
        return pd.DataFrame(
            columns=("price_source", "ticker_normalized", "security_id", "date", "close")
        )

    def fake_build_orders(*, selected, **_kwargs):
        assert pd.api.types.is_datetime64_any_dtype(selected["entry_date"])
        assert pd.api.types.is_datetime64_any_dtype(selected["exit_date"])
        return pd.DataFrame()

    monkeypatch.setattr(portfolio, "load_prices", fake_load_prices)
    monkeypatch.setattr(portfolio, "build_price_lookup", lambda _prices: {})
    monkeypatch.setattr(portfolio, "build_orders", fake_build_orders)

    result = portfolio.simulate_fixed_capital(
        db_path="unused.db",
        test=test,
        test_scores=np.array([0.9]),
        q90=0.8,
        q95=0.95,
        capital=12000.0,
        p90_notional=250.0,
        p95_notional=500.0,
    )

    assert captured["start_date"] == pd.Timestamp("2022-01-03")
    assert captured["end_date"] == pd.Timestamp("2022-03-18")
    assert result["selected_signals"] == 1


def test_fixed_capital_rejects_invalid_selected_dates(monkeypatch):
    test = pd.DataFrame(
        [
            {
                "year": 2022,
                "source_purchase_id": 1,
                "ticker_normalized": "AAA",
                "row_source": "historical",
                "entry_date": "not-a-date",
                "exit_date": "2022-02-01",
            }
        ]
    )
    monkeypatch.setattr(
        portfolio,
        "spy_monthly_dca_benchmark_for_test_year",
        lambda *_args, **_kwargs: {
            "spy_monthly_dca_return": 0.0,
            "spy_total_return": 0.0,
        },
    )

    with pytest.raises(ValueError, match="invalid entry_date"):
        portfolio.simulate_fixed_capital(
            db_path="unused.db",
            test=test,
            test_scores=np.array([0.9]),
            q90=0.8,
            q95=0.95,
            capital=12000.0,
            p90_notional=250.0,
            p95_notional=500.0,
        )


# --- run_equity_simulation ---------------------------------------------------

def _one_order_setup():
    cal = pd.DatetimeIndex(pd.date_range("2022-01-03", periods=25, freq="B"))
    key = ("historical", "AAA")
    series = pd.Series(np.linspace(100.0, 110.0, len(cal)), index=cal)  # +10% over hold
    lookup = {key: series}
    buy, sell = cal[0], cal[20]
    orders = pd.DataFrame([{
        "source_purchase_id": 1, "ticker_normalized": "AAA",
        "buy_date": buy, "sell_date": sell,
        "buy_price": float(series.loc[buy]), "sell_price": float(series.loc[sell]),
        "score": 0.9, "notional": 1000.0, "price_key": key,
    }])
    return orders, lookup, cal


def test_cost_reduces_ending_equity_and_fills_once():
    # Capital headroom (2000 vs 1000 notional) so the cost itself does not block the fill.
    orders, lookup, cal = _one_order_setup()
    eq0, filled0, skip0, fo0 = run_equity_simulation(orders, lookup, cal, capital=2000.0, cost_bps=0.0)
    eqc, filledc, skipc, foc = run_equity_simulation(orders, lookup, cal, capital=2000.0, cost_bps=50.0)
    assert filled0 == 1 and filledc == 1
    assert skip0 == 0 and skipc == 0
    assert eqc["equity"].iloc[-1] < eq0["equity"].iloc[-1]  # round-trip cost lowers the book


def test_cost_at_full_capital_blocks_fill():
    # When notional == capital, even a small per-side cost makes the order unaffordable.
    orders, lookup, cal = _one_order_setup()
    eq, filled, skipped, fo = run_equity_simulation(orders, lookup, cal, capital=1000.0, cost_bps=50.0)
    assert filled == 0 and skipped == 1


def test_cash_constraint_skips_unaffordable_order():
    orders, lookup, cal = _one_order_setup()
    eq, filled, skipped, fo = run_equity_simulation(orders, lookup, cal, capital=500.0, cost_bps=0.0)
    assert filled == 0 and skipped == 1
    assert eq["equity"].iloc[-1] == pytest.approx(500.0)  # never invested


def test_zero_cost_matches_hand_computed_return():
    orders, lookup, cal = _one_order_setup()
    eq, filled, skipped, fo = run_equity_simulation(orders, lookup, cal, capital=1000.0, cost_bps=0.0)
    # Bought 1000 at 100, sold at the +20-session price; ending equity = 1000 * (sell/buy).
    buy_price, sell_price = 100.0, float(np.linspace(100.0, 110.0, len(cal))[20])
    assert eq["equity"].iloc[-1] == pytest.approx(1000.0 * sell_price / buy_price)
