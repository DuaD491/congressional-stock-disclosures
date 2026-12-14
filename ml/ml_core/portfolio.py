"""Fixed-capital portfolio simulation and SPY benchmarks.

Moved verbatim from ``ml/fixed_capital_portfolio_backtest.py`` (simulation)
and ``ml/simple_portfolio_backtest.py`` (``load_prices``) so that every
experiment shares one implementation.

Execution model: signals are test rows whose score reaches the validation
90th percentile; entry is the next trading close after the event entry date,
positions close after ``TRADING_HOLD_DAYS`` trading sessions, and cash
availability is enforced. Two SPY benchmarks are reported: monthly DCA and a
trade-matched benchmark that mirrors each filled order on SPY.
"""
import sqlite3

import numpy as np
import pandas as pd

TRADING_HOLD_DAYS = 20
TRADING_DAYS_PER_YEAR = 252

# Risk-metric keys, defaulted to NaN for the empty-portfolio branches so every
# simulate_fixed_capital row carries the same schema.
_EMPTY_RISK = {
    "portfolio_sharpe": float("nan"),
    "portfolio_sortino": float("nan"),
    "portfolio_annualized_vol": float("nan"),
    "portfolio_max_drawdown": float("nan"),
    "portfolio_information_ratio_vs_spy": float("nan"),
    "spy_daily_sharpe": float("nan"),
    "spy_max_drawdown": float("nan"),
}


def load_prices(
    db_path: str,
    *,
    historical_tickers: list[str],
    live_security_ids: list[int],
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
) -> pd.DataFrame:
    """Daily closes for historical tickers and live security ids."""
    conn = sqlite3.connect(db_path)
    frames = []
    if historical_tickers:
        placeholders = ",".join("?" for _ in historical_tickers)
        frames.append(
            pd.read_sql_query(
                f"""
                SELECT 'historical' AS price_source, ticker_normalized, NULL AS security_id, date, close
                FROM ml_baseline_prices_daily
                WHERE ticker_normalized IN ({placeholders})
                  AND date >= ?
                  AND date <= ?
                """,
                conn,
                params=[*historical_tickers, start_date.strftime("%Y-%m-%d"), end_date.strftime("%Y-%m-%d")],
            )
        )
    if live_security_ids:
        placeholders = ",".join("?" for _ in live_security_ids)
        frames.append(
            pd.read_sql_query(
                f"""
                SELECT 'live_pipeline' AS price_source, s.ticker_primary AS ticker_normalized, pd.security_id, pd.date, pd.close
                FROM prices_daily pd
                JOIN securities s ON s.id = pd.security_id
                WHERE pd.security_id IN ({placeholders})
                  AND pd.date >= ?
                  AND pd.date <= ?
                """,
                conn,
                params=[*live_security_ids, start_date.strftime("%Y-%m-%d"), end_date.strftime("%Y-%m-%d")],
            )
        )
    conn.close()
    prices = pd.concat(frames, ignore_index=True, sort=False) if frames else pd.DataFrame()
    prices["date"] = pd.to_datetime(prices["date"])
    return prices.sort_values(["ticker_normalized", "date"]).reset_index(drop=True)


def price_key(row: pd.Series) -> tuple[str, object]:
    if row.get("row_source", "historical") == "live_pipeline" and pd.notna(row.get("security_id")):
        return ("live_pipeline", int(row["security_id"]))
    return ("historical", row["ticker_normalized"])


def build_price_lookup(prices: pd.DataFrame) -> dict[tuple[str, object], pd.Series]:
    out = {}
    historical = prices[prices["price_source"].eq("historical")]
    for ticker, group in historical.groupby("ticker_normalized", sort=False):
        out[("historical", ticker)] = group.set_index("date")["close"].sort_index()

    live = prices[prices["price_source"].eq("live_pipeline")].copy()
    live["security_id"] = pd.to_numeric(live["security_id"], errors="coerce").astype("Int64")
    for security_id, group in live.dropna(subset=["security_id"]).groupby("security_id", sort=False):
        out[("live_pipeline", int(security_id))] = group.set_index("date")["close"].sort_index()
    return out


def load_spy_prices(db_path: str, start_date: pd.Timestamp, end_date: pd.Timestamp) -> pd.Series:
    conn = sqlite3.connect(db_path)
    spy = pd.read_sql_query(
        """
        SELECT pd.date, pd.close
        FROM prices_daily pd
        JOIN securities s ON s.id = pd.security_id
        WHERE s.ticker_primary = 'SPY'
          AND pd.date >= ?
          AND pd.date <= ?
        ORDER BY pd.date
        """,
        conn,
        params=[start_date.strftime("%Y-%m-%d"), end_date.strftime("%Y-%m-%d")],
    )
    conn.close()
    spy["date"] = pd.to_datetime(spy["date"])
    return spy.set_index("date")["close"].sort_index()


def spy_monthly_dca_return(spy: pd.Series, *, capital: float) -> float:
    """Invest 1/12 of starting capital into SPY on each available benchmark month."""
    if spy.empty:
        return 0.0

    monthly_notional = float(capital) / 12.0
    cash = float(capital)
    shares = 0.0
    last_price = float(spy.iloc[-1])

    months = pd.period_range(spy.index.min().to_period("M"), spy.index.max().to_period("M"), freq="M")
    for month in months:
        if cash <= 1e-9:
            break
        month_start = month.to_timestamp()
        month_end = month.to_timestamp(how="end")
        month_prices = spy[(spy.index >= month_start) & (spy.index <= month_end)]
        if month_prices.empty:
            continue
        notional = min(monthly_notional, cash)
        shares += notional / float(month_prices.iloc[0])
        cash -= notional

    ending_equity = cash + shares * last_price
    return float(ending_equity / float(capital) - 1.0)


def infer_test_year(test: pd.DataFrame) -> int | None:
    if "year" in test.columns:
        years = pd.to_numeric(test["year"], errors="coerce").dropna().astype(int).unique()
        if len(years) == 1:
            return int(years[0])
    if "entry_date" in test.columns:
        years = pd.to_datetime(test["entry_date"], errors="coerce").dropna().dt.year.unique()
        if len(years) == 1:
            return int(years[0])
    if "filed_date" in test.columns:
        years = pd.to_datetime(test["filed_date"], errors="coerce").dropna().dt.year.unique()
        if len(years) == 1:
            return int(years[0])
    return None


def spy_monthly_dca_benchmark_for_test_year(
    db_path: str,
    test: pd.DataFrame,
    *,
    capital: float,
) -> dict[str, object]:
    test_year = infer_test_year(test)
    if test_year is None:
        return {
            "spy_benchmark_year": None,
            "spy_benchmark_start": None,
            "spy_benchmark_end": None,
            "spy_benchmark_trading_days": 0,
            "spy_monthly_dca_return": 0.0,
            "spy_total_return": 0.0,
        }

    start_date = pd.Timestamp(year=test_year, month=1, day=1)
    end_date = pd.Timestamp(year=test_year, month=12, day=31)
    spy = load_spy_prices(db_path, start_date, end_date)
    if spy.empty:
        return {
            "spy_benchmark_year": test_year,
            "spy_benchmark_start": None,
            "spy_benchmark_end": None,
            "spy_benchmark_trading_days": 0,
            "spy_monthly_dca_return": 0.0,
            "spy_total_return": 0.0,
        }

    monthly_dca_return = spy_monthly_dca_return(spy, capital=capital)
    return {
        "spy_benchmark_year": test_year,
        "spy_benchmark_start": spy.index.min().strftime("%Y-%m-%d"),
        "spy_benchmark_end": spy.index.max().strftime("%Y-%m-%d"),
        "spy_benchmark_trading_days": int(len(spy)),
        "spy_monthly_dca_return": monthly_dca_return,
        # Backward-compatible alias used by existing experiment scripts.
        "spy_total_return": monthly_dca_return,
    }


def market_timing_diagnostics(test: pd.DataFrame, selected: pd.DataFrame) -> dict[str, float]:
    def numeric_values(frame: pd.DataFrame, column: str) -> pd.Series:
        if column not in frame.columns:
            return pd.Series(dtype=float)
        return pd.to_numeric(frame[column], errors="coerce")

    def mean_return(frame: pd.DataFrame, column: str) -> float:
        values = numeric_values(frame, column).dropna()
        return float(values.mean()) if not values.empty else float("nan")

    def negative_share(frame: pd.DataFrame, column: str) -> float:
        values = numeric_values(frame, column).dropna()
        return float((values < 0.0).mean()) if not values.empty else float("nan")

    def relative_win_raw_loss_share(frame: pd.DataFrame) -> float:
        excess = numeric_values(frame, "excess_return_20d")
        raw = numeric_values(frame, "forward_return_20d")
        valid = excess.notna() & raw.notna()
        if not valid.any():
            return float("nan")
        return float(((excess[valid] > 0.0) & (raw[valid] < 0.0)).mean())

    return {
        "test_mean_spy_20d_return": mean_return(test, "benchmark_return_20d"),
        "selected_mean_spy_20d_return": mean_return(selected, "benchmark_return_20d"),
        "test_negative_spy_20d_share": negative_share(test, "benchmark_return_20d"),
        "selected_negative_spy_20d_share": negative_share(selected, "benchmark_return_20d"),
        "test_relative_win_raw_loss_share": relative_win_raw_loss_share(test),
        "selected_relative_win_raw_loss_share": relative_win_raw_loss_share(selected),
    }


def spy_trade_matched_return(
    *,
    spy: pd.Series,
    filled_orders: list[dict[str, object]],
    capital: float,
    cost_bps: float = 0.0,
    flat_fee: float = 0.0,
) -> tuple[float, int]:
    """Apply filled strategy notionals and holding dates to SPY, leaving other cash idle.

    ``cost_bps`` applies the SAME per-side transaction cost the strategy book
    pays (see ``run_equity_simulation``), so a cost sweep compares like with
    like instead of a cost-laden portfolio against a frictionless benchmark.
    ``cost_bps=0.0`` reproduces the cost-free benchmark exactly.
    """
    if spy.empty or not filled_orders:
        return 0.0, 0

    cost = float(cost_bps) / 10000.0
    pnl = 0.0
    matched = 0
    for order in filled_orders:
        buy_date = pd.Timestamp(order["buy_date"])
        sell_date = pd.Timestamp(order["sell_date"])
        buy_prices = spy[spy.index >= buy_date]
        sell_prices = spy[spy.index >= sell_date]
        if buy_prices.empty or sell_prices.empty:
            continue
        buy_price = float(buy_prices.iloc[0])
        sell_price = float(sell_prices.iloc[0])
        notional = float(order["notional"])
        # Mirror of the book's cost model: pay notional*(1+cost) + flat fee at
        # buy, receive shares*sell*(1-cost) - flat fee at sell.
        pnl += notional * ((sell_price / buy_price) * (1.0 - cost) - (1.0 + cost)) - 2.0 * float(flat_fee)
        matched += 1
    return float(pnl / float(capital)), matched


def build_orders(
    *,
    selected: pd.DataFrame,
    price_lookup: dict[tuple[str, object], pd.Series],
    q95: float,
    p90_notional: float,
    p95_notional: float,
    hold_days: int = TRADING_HOLD_DAYS,
) -> pd.DataFrame:
    """One order per selected signal: buy the next close after ``entry_date``,
    sell ``hold_days`` sessions later. Signals whose price series lacks the
    ``hold_days`` future sessions are dropped (affects the most recent rows,
    increasingly so for longer holds)."""
    orders = []
    selected = selected.sort_values(["entry_date", "score"], ascending=[True, False]).copy()
    for row in selected.itertuples(index=False):
        series = price_lookup.get(price_key(pd.Series(row._asdict())))
        if series is None:
            continue
        future = series[series.index > row.entry_date]
        if len(future) <= hold_days:
            continue
        buy_date = future.index[0]
        sell_date = future.index[hold_days]
        buy_price = float(future.iloc[0])
        sell_price = float(future.iloc[hold_days])
        notional = p95_notional if row.score >= q95 else p90_notional
        orders.append(
            {
                "source_purchase_id": row.source_purchase_id,
                "ticker_normalized": row.ticker_normalized,
                "buy_date": buy_date,
                "sell_date": sell_date,
                "buy_price": buy_price,
                "sell_price": sell_price,
                "score": float(row.score),
                "notional": float(notional),
                "price_key": price_key(pd.Series(row._asdict())),
            }
        )
    return pd.DataFrame(orders)


def compute_risk_metrics(
    equity: pd.DataFrame,
    *,
    benchmark_prices: pd.Series | None = None,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
    risk_free_rate: float = 0.0,
) -> dict[str, float]:
    """Risk/return metrics from a daily equity curve.

    ``equity`` must have ``date`` and ``equity`` columns. ``benchmark_prices`` is
    an optional daily close series (indexed by date), aligned to the equity dates
    for the information ratio and a benchmark Sharpe. ``risk_free_rate`` is
    annualized. Returns NaNs when there is too little history or zero variance.

    Note: for a sparsely-invested book (cash sits idle between 20-day holds) this
    is the *whole-book* Sharpe and carries cash drag; read it together with the
    information ratio vs SPY.
    """
    nan = float("nan")
    base = {
        "sharpe": nan,
        "sortino": nan,
        "annualized_volatility": nan,
        "annualized_return": nan,
        "max_drawdown": nan,
        "information_ratio": nan,
        "benchmark_sharpe": nan,
        "benchmark_max_drawdown": nan,
    }
    if equity is None or equity.empty:
        return base
    eq = equity.copy()
    eq["date"] = pd.to_datetime(eq["date"])
    values = eq.sort_values("date")["equity"].astype(float).to_numpy()
    if len(values) < 2 or values[0] <= 0:
        return base
    rets = pd.Series(values).pct_change().dropna().to_numpy()
    if rets.size == 0:
        return base
    ppy = float(periods_per_year)
    rf_per = risk_free_rate / ppy
    sd = float(np.std(rets, ddof=1)) if rets.size > 1 else 0.0
    mean_excess = float(np.mean(rets - rf_per))
    # Downside relative to the same per-period target as the numerator, so
    # Sortino stays consistent when risk_free_rate != 0.
    downside = rets[rets < rf_per]
    dsd = float(np.sqrt(np.mean(downside ** 2))) if downside.size else 0.0
    peak = np.maximum.accumulate(values)
    out = dict(base)
    out["sharpe"] = mean_excess / sd * np.sqrt(ppy) if sd > 0 else nan
    out["sortino"] = mean_excess / dsd * np.sqrt(ppy) if dsd > 0 else nan
    out["annualized_volatility"] = sd * np.sqrt(ppy)
    out["annualized_return"] = (values[-1] / values[0]) ** (ppy / rets.size) - 1.0
    out["max_drawdown"] = float((values / peak - 1.0).min())

    if benchmark_prices is not None and not benchmark_prices.empty:
        bench = benchmark_prices.copy()
        bench.index = pd.to_datetime(bench.index)
        bench = bench.reindex(eq.sort_values("date")["date"]).astype(float).ffill()
        bvals = bench.to_numpy()
        if np.isfinite(bvals).all() and bvals.size >= 2 and bvals[0] > 0:
            brets = pd.Series(bvals).pct_change().dropna().to_numpy()
            m = min(rets.size, brets.size)
            if m > 1:
                diff = rets[-m:] - brets[-m:]
                diff_sd = float(np.std(diff, ddof=1))
                bsd = float(np.std(brets, ddof=1))
                out["information_ratio"] = float(np.mean(diff) / diff_sd * np.sqrt(ppy)) if diff_sd > 0 else nan
                out["benchmark_sharpe"] = float(np.mean(brets - rf_per) / bsd * np.sqrt(ppy)) if bsd > 0 else nan
                bpeak = np.maximum.accumulate(bvals)
                out["benchmark_max_drawdown"] = float((bvals / bpeak - 1.0).min())
    return out


def run_equity_simulation(
    orders: pd.DataFrame,
    price_lookup: dict[tuple[str, object], pd.Series],
    calendar: pd.DatetimeIndex,
    *,
    capital: float,
    cost_bps: float = 0.0,
    record_equity: bool = True,
) -> tuple[pd.DataFrame, int, int, list[dict[str, object]]]:
    """Daily fixed-capital simulation over ``calendar``.

    ``cost_bps`` charges a per-side cost of ``cost_bps`` basis points of traded
    notional (commissions + slippage), as extra cash out at buy and reduced
    proceeds at sell. ``cost_bps=0.0`` reproduces the cost-free book exactly.
    Returns ``(equity_df, orders_filled, orders_skipped_cash, filled_orders)``.
    ``record_equity=False`` skips valuations for a cash/fill audit, returning
    an empty equity frame without changing order decisions. Fill records retain
    the instrument and source ID so simultaneous orders remain distinguishable.
    """
    cost = float(cost_bps) / 10000.0
    orders_by_buy = {day: group.sort_values("score", ascending=False) for day, group in orders.groupby("buy_date")}

    cash = float(capital)
    positions: list[dict[str, object]] = []
    equity_rows: list[dict[str, object]] = []
    filled = 0
    skipped_cash = 0
    filled_orders: list[dict[str, object]] = []

    for day in calendar:
        remaining_positions = []
        for position in positions:
            if position["sell_date"] <= day:
                cash += position["shares"] * position["sell_price"] * (1.0 - cost)
            else:
                remaining_positions.append(position)
        positions = remaining_positions

        if day in orders_by_buy:
            for order in orders_by_buy[day].itertuples(index=False):
                total_cost = order.notional * (1.0 + cost)
                if cash + 1e-9 < total_cost:
                    skipped_cash += 1
                    continue
                cash -= total_cost
                positions.append(
                    {
                        "price_key": order.price_key,
                        "shares": order.notional / order.buy_price,
                        "sell_date": order.sell_date,
                        "sell_price": order.sell_price,
                    }
                )
                filled_orders.append(
                    {
                        "buy_date": order.buy_date,
                        "sell_date": order.sell_date,
                        "notional": order.notional,
                        "price_key": order.price_key,
                        "source_purchase_id": getattr(order, "source_purchase_id", None),
                    }
                )
                filled += 1

        if not record_equity:
            continue
        market_value = 0.0
        for position in positions:
            series = price_lookup[position["price_key"]]
            close = series.reindex(series.index.union(pd.DatetimeIndex([day]))).sort_index().ffill().loc[day]
            market_value += position["shares"] * float(close)
        equity_rows.append({"date": day, "equity": cash + market_value, "cash": cash, "open_positions": len(positions)})

    return pd.DataFrame(equity_rows, columns=["date", "equity", "cash", "open_positions"]), filled, skipped_cash, filled_orders


def simulate_orders_with_capacity(
    intents: pd.DataFrame,
    price_lookup: dict[tuple[str, object], pd.Series],
    calendar: pd.DatetimeIndex,
    *,
    capital: float,
    hold_days: int = TRADING_HOLD_DAYS,
    cost_bps: float = 0.0,
    flat_fee: float = 0.0,
    capacity_mode: str = "baseline",
    queue_sessions: int = 5,
    min_partial_notional: float = 50.0,
    calm_double_threshold: int = 0,
    calm_multiplier: float = 2.0,
    idle_hold_extension_sessions: int = 0,
    idle_hold_max_sessions: int | None = None,
    record_equity: bool = True,
) -> tuple[pd.DataFrame, dict[str, int], list[dict[str, object]]]:
    """Intent-based fixed-capital simulation with capacity handling.

    ``intents`` rows carry ``entry_date``, ``score``, ``notional``, and a
    precomputed ``price_key``. Each intent's fill attempts happen at its
    stock's own closes after ``entry_date`` (attempt 0 = the next close, as in
    ``build_orders``); a fill holds ``hold_days`` sessions from the ACTUAL
    fill session. Costs: per-side ``cost_bps`` of traded notional plus a
    per-side ``flat_fee``.

    Capacity modes used by the pre-specified sensitivity:
      baseline    unaffordable orders are dropped (matches run_equity_simulation)
      queue       unaffordable orders retry at later closes, up to
                  ``queue_sessions`` extra sessions, then drop
      queue_half  like ``queue``, but on days where >= 2 queued retries are
                  due, every QUEUED fill uses half its notional (fresh
                  same-day orders unchanged) — spreads freed cash across more
                  names when the queue is crowded
      cash_split  partially fill with the available cash, minimum
                  ``min_partial_notional``; below that, drop

    Orthogonal pre-specified sizing rule (``calm_double``): when
    ``calm_double_threshold`` > 0 and FEWER than that many orders are due on a
    day (fresh arrivals + queued retries — the day's order book, so the first
    burst day correctly reads busy), that day's fills use
    ``calm_multiplier`` x notional; if cash covers the standard notional but
    not the scaled one, the fill falls back to standard (safety-first).
    ``calm_double_threshold=0`` (default) disables the rule entirely.

    Optional idle hold extension: when ``idle_hold_extension_sessions`` is
    positive, each open position is reviewed first after ``hold_days`` stock
    sessions. If no fresh or retried intent is due that day, the review is
    deferred by the configured number of stock sessions. The question repeats
    until ``idle_hold_max_sessions``. A position exits at a review when an
    intent is due, or unconditionally at the maximum. The due order book is
    determined before the exit, and sales are processed before purchases at
    that close. Both settings default to disabled, preserving the fixed hold.

    Leakage-safe: fills use only current cash state and that session's close.
    Returns (equity_df, stats, filled_orders); stats counts fills (full /
    partial / after-queue) and drops (cash / unpriceable).
    ``record_equity=False`` skips only valuations, for a cash/fill audit.
    """
    if capacity_mode not in ("baseline", "queue", "queue_half", "cash_split"):
        raise ValueError(f"unknown capacity_mode: {capacity_mode!r}")
    queue_like = capacity_mode in ("queue", "queue_half")
    cost = float(cost_bps) / 10000.0
    fee = float(flat_fee)
    extension = int(idle_hold_extension_sessions)
    dynamic_hold = extension > 0
    if extension < 0:
        raise ValueError("idle_hold_extension_sessions cannot be negative")
    if dynamic_hold:
        if idle_hold_max_sessions is None:
            raise ValueError(
                "idle_hold_max_sessions is required when idle hold extension is enabled"
            )
        max_hold = int(idle_hold_max_sessions)
        if max_hold <= hold_days:
            raise ValueError("idle_hold_max_sessions must exceed hold_days")
        if (max_hold - hold_days) % extension != 0:
            raise ValueError(
                "idle hold range must be divisible by idle_hold_extension_sessions"
            )
    else:
        if idle_hold_max_sessions is not None:
            raise ValueError(
                "idle_hold_max_sessions requires idle_hold_extension_sessions"
            )
        max_hold = int(hold_days)

    pending: list[dict[str, object]] = []
    stats = {
        "intents": int(len(intents)),
        "filled": 0,
        "filled_full": 0,
        "filled_partial": 0,
        "filled_halved": 0,
        "filled_scaled_up": 0,
        "filled_after_queue": 0,
        "dropped_cash": 0,
        "dropped_unpriceable": 0,
        "hold_extensions": 0,
        "exits_for_waiting_orders": 0,
        "exits_at_max_hold": 0,
    }
    max_attempts = queue_sessions if queue_like else 0
    for row in intents.sort_values(["entry_date", "score"], ascending=[True, False]).itertuples(index=False):
        series = price_lookup.get(row.price_key)
        if series is None:
            stats["dropped_unpriceable"] += 1
            continue
        future = series[series.index > pd.Timestamp(row.entry_date)]
        if len(future) <= hold_days:
            stats["dropped_unpriceable"] += 1
            continue
        pending.append(
            {
                "dates": future.index,
                "px": future.to_numpy(dtype=float),
                "attempt": 0,
                "max_attempt": min(max_attempts, len(future) - hold_days - 1),
                "score": float(row.score),
                "notional": float(row.notional),
                "price_key": row.price_key,
                # optional passthrough so callers can map fills back to intents
                "intent_id": getattr(row, "intent_id", None),
            }
        )

    cash = float(capital)
    positions: list[dict[str, object]] = []
    equity_rows: list[dict[str, object]] = []
    filled_orders: list[dict[str, object]] = []

    for day in calendar:
        # The dynamic exit decision uses only the order book known on this day.
        # Determine it before reviewing positions, then sell before buying.
        due = [p for p in pending if p["dates"][p["attempt"]] <= day]
        remaining = []
        for position in positions:
            if position["sell_date"] > day:
                remaining.append(position)
                continue

            if (
                dynamic_hold
                and position["hold_sessions"] < max_hold
                and not due
                and position["sell_index"] + extension
                < len(position["dates"])
            ):
                next_index = position["sell_index"] + extension
                if next_index - position["buy_index"] <= max_hold:
                    position["sell_index"] = next_index
                    position["hold_sessions"] = next_index - position["buy_index"]
                    position["sell_date"] = position["dates"][next_index]
                    position["sell_price"] = float(position["px"][next_index])
                    position["fill_record"]["sell_date"] = position["sell_date"]
                    position["fill_record"]["actual_hold_sessions"] = position[
                        "hold_sessions"
                    ]
                    stats["hold_extensions"] += 1
                    remaining.append(position)
                    continue

            cash += (
                position["shares"] * position["sell_price"] * (1.0 - cost) - fee
            )
            if dynamic_hold:
                if due and position["hold_sessions"] < max_hold:
                    stats["exits_for_waiting_orders"] += 1
                elif position["hold_sessions"] >= max_hold:
                    stats["exits_at_max_hold"] += 1
        positions = remaining

        if due:
            due.sort(key=lambda p: -p["score"])
            still_pending = [p for p in pending if p["dates"][p["attempt"]] > day]
            # queue_half: with a crowded queue (>= 2 retries due today), every
            # QUEUED fill today uses half its notional to reach more names.
            n_queued_due = sum(1 for p in due if p["attempt"] > 0)
            halve_queued = capacity_mode == "queue_half" and n_queued_due >= 2
            # calm_double: a quiet order book (< threshold orders due today)
            # scales the day's fills up, with standard-size fallback below.
            calm_day = 0 < calm_double_threshold and len(due) < calm_double_threshold
            for p in due:
                k = p["attempt"]
                buy_price = float(p["px"][k])
                notional = p["notional"]
                if halve_queued and k > 0:
                    notional = notional / 2.0
                scaled = notional * calm_multiplier if calm_day else notional
                fill_notional = 0.0
                if capacity_mode == "cash_split":
                    available = (cash - fee) / (1.0 + cost)
                    fill_notional = min(scaled, max(available, 0.0))
                    if fill_notional < min_partial_notional:
                        fill_notional = 0.0
                elif cash + 1e-9 >= scaled * (1.0 + cost) + fee:
                    fill_notional = scaled
                elif calm_day and cash + 1e-9 >= notional * (1.0 + cost) + fee:
                    fill_notional = notional  # safety-first fallback to standard

                if fill_notional > 0.0:
                    cash -= fill_notional * (1.0 + cost) + fee
                    sell_idx = k + hold_days
                    fill_record = {
                        "buy_date": p["dates"][k],
                        "sell_date": p["dates"][sell_idx],
                        "notional": fill_notional,
                        "price_key": p["price_key"],
                        "intent_id": p["intent_id"],
                        "actual_hold_sessions": int(hold_days),
                    }
                    positions.append(
                        {
                            "price_key": p["price_key"],
                            "shares": fill_notional / buy_price,
                            "sell_date": p["dates"][sell_idx],
                            "sell_price": float(p["px"][sell_idx]),
                            "dates": p["dates"],
                            "px": p["px"],
                            "buy_index": k,
                            "sell_index": sell_idx,
                            "hold_sessions": int(hold_days),
                            "fill_record": fill_record,
                        }
                    )
                    filled_orders.append(fill_record)
                    stats["filled"] += 1
                    stats["filled_full" if fill_notional >= notional - 1e-9 else "filled_partial"] += 1
                    if fill_notional > notional + 1e-9:
                        stats["filled_scaled_up"] += 1
                    if halve_queued and k > 0:
                        stats["filled_halved"] += 1
                    if k > 0:
                        stats["filled_after_queue"] += 1
                elif queue_like and k < p["max_attempt"]:
                    p["attempt"] = k + 1
                    still_pending.append(p)
                else:
                    stats["dropped_cash"] += 1
            pending = still_pending

        if not record_equity:
            continue
        market_value = 0.0
        for position in positions:
            series = price_lookup[position["price_key"]]
            close = series.reindex(series.index.union(pd.DatetimeIndex([day]))).sort_index().ffill().loc[day]
            market_value += position["shares"] * float(close)
        equity_rows.append({"date": day, "equity": cash + market_value, "cash": cash, "open_positions": len(positions)})

    # Intents whose next attempt lies beyond the calendar never activated.
    stats["not_activated"] = len(pending)
    return pd.DataFrame(equity_rows, columns=["date", "equity", "cash", "open_positions"]), stats, filled_orders


def simulate_fixed_capital(
    *,
    db_path: str,
    test: pd.DataFrame,
    test_scores,
    q90: float,
    q95: float,
    capital: float,
    p90_notional: float,
    p95_notional: float,
    cost_bps: float = 0.0,
    equity_csv: str | None = None,
    hold_days: int = TRADING_HOLD_DAYS,
) -> dict[str, object]:
    """Fixed-capital simulation. ``equity_csv`` (optional) writes the daily
    equity curve behind the risk metrics, so Sharpe/drawdown are reproducible
    from artifacts; it is only written when a simulation actually runs.
    ``hold_days`` sets the selling horizon in trading sessions (default 20,
    the labeled horizon); signals, scores, and thresholds are unchanged, so a
    longer hold reuses the SAME model decisions and only defers the exit."""
    spy_benchmark = spy_monthly_dca_benchmark_for_test_year(db_path, test, capital=capital)
    selected = test[test_scores >= q90].copy()
    selected["score"] = test_scores[test_scores >= q90]
    timing_diagnostics = market_timing_diagnostics(test, selected)
    if selected.empty:
        return {
            **spy_benchmark,
            **timing_diagnostics,
            "selected_signals": 0,
            "orders_built": 0,
            "orders_filled": 0,
            "orders_skipped_cash": 0,
            "spy_trade_matched_orders": 0,
            "spy_trade_matched_return": 0.0,
            "portfolio_total_return": 0.0,
            "portfolio_excess_total_return": 0.0 - float(spy_benchmark["spy_total_return"]),
            "portfolio_excess_vs_monthly_spy": 0.0 - float(spy_benchmark["spy_total_return"]),
            "portfolio_excess_vs_trade_matched_spy": 0.0,
            "cost_bps": float(cost_bps),
            "hold_days": int(hold_days),
            **_EMPTY_RISK,
        }

    for column in ("entry_date", "exit_date"):
        if column not in selected.columns:
            raise ValueError(f"selected portfolio events are missing required {column}")
        selected[column] = pd.to_datetime(selected[column], errors="coerce")
        invalid = selected[column].isna()
        if invalid.any():
            raise ValueError(
                f"selected portfolio events contain {int(invalid.sum())} "
                f"invalid {column} value(s)"
            )

    start_date = selected["entry_date"].min()
    # The event exit_date reflects the 20-session label window; longer holds
    # need more future prices (~1.4 calendar days per extra session, x2 slack).
    end_date = selected["exit_date"].max() + pd.Timedelta(
        days=45 + max(0, hold_days - TRADING_HOLD_DAYS) * 2
    )
    historical_tickers = sorted(
        selected[selected["row_source"].ne("live_pipeline")]["ticker_normalized"].dropna().unique().tolist()
    )
    live_security_ids = (
        selected[selected["row_source"].eq("live_pipeline")]["security_id"]
        .dropna()
        .astype(int)
        .unique()
        .tolist()
        if "security_id" in selected.columns
        else []
    )
    prices = load_prices(
        db_path,
        historical_tickers=historical_tickers,
        live_security_ids=live_security_ids,
        start_date=start_date,
        end_date=end_date,
    )
    price_lookup = build_price_lookup(prices)
    orders = build_orders(
        selected=selected,
        price_lookup=price_lookup,
        q95=q95,
        p90_notional=p90_notional,
        p95_notional=p95_notional,
        hold_days=hold_days,
    )
    if orders.empty:
        return {
            **spy_benchmark,
            **timing_diagnostics,
            "selected_signals": int(len(selected)),
            "orders_built": 0,
            "orders_filled": 0,
            "orders_skipped_cash": 0,
            "spy_trade_matched_orders": 0,
            "spy_trade_matched_return": 0.0,
            "portfolio_total_return": 0.0,
            "portfolio_excess_total_return": 0.0 - float(spy_benchmark["spy_total_return"]),
            "portfolio_excess_vs_monthly_spy": 0.0 - float(spy_benchmark["spy_total_return"]),
            "portfolio_excess_vs_trade_matched_spy": 0.0,
            "cost_bps": float(cost_bps),
            "hold_days": int(hold_days),
            **_EMPTY_RISK,
        }

    sim_start = orders["buy_date"].min()
    sim_end = orders["sell_date"].max()
    spy = load_spy_prices(db_path, sim_start, sim_end)
    calendar = spy.index
    equity, filled, skipped_cash, filled_orders = run_equity_simulation(
        orders, price_lookup, calendar, capital=capital, cost_bps=cost_bps
    )
    if equity_csv:
        equity.to_csv(equity_csv, index=False)
    portfolio_total_return = float(equity["equity"].iloc[-1] / capital - 1.0)
    spy_total_return = float(spy_benchmark["spy_total_return"])
    trade_matched_spy_return, trade_matched_orders = spy_trade_matched_return(
        spy=spy,
        filled_orders=filled_orders,
        capital=capital,
        cost_bps=cost_bps,
    )
    trading_days = int(len(calendar))
    portfolio_cagr = float((1.0 + portfolio_total_return) ** (252.0 / trading_days) - 1.0)
    spy_days = int(spy_benchmark["spy_benchmark_trading_days"])
    spy_cagr = float((1.0 + spy_total_return) ** (252.0 / spy_days) - 1.0) if spy_days else 0.0
    risk = compute_risk_metrics(equity, benchmark_prices=spy)

    return {
        **spy_benchmark,
        **timing_diagnostics,
        "test_start": sim_start.strftime("%Y-%m-%d"),
        "test_end": sim_end.strftime("%Y-%m-%d"),
        "trading_days": trading_days,
        "selected_signals": int(len(selected)),
        "orders_built": int(len(orders)),
        "orders_filled": int(filled),
        "orders_skipped_cash": int(skipped_cash),
        "avg_open_positions": float(equity["open_positions"].mean()),
        "max_open_positions": int(equity["open_positions"].max()),
        "ending_cash": float(equity["cash"].iloc[-1]),
        "ending_equity": float(equity["equity"].iloc[-1]),
        "spy_trade_matched_orders": int(trade_matched_orders),
        "spy_trade_matched_return": trade_matched_spy_return,
        "portfolio_total_return": portfolio_total_return,
        "portfolio_excess_total_return": portfolio_total_return - spy_total_return,
        "portfolio_excess_vs_monthly_spy": portfolio_total_return - spy_total_return,
        "portfolio_excess_vs_trade_matched_spy": portfolio_total_return - trade_matched_spy_return,
        "portfolio_cagr": portfolio_cagr,
        "spy_cagr": spy_cagr,
        "portfolio_excess_cagr": portfolio_cagr - spy_cagr,
        "cost_bps": float(cost_bps),
        "hold_days": int(hold_days),
        "portfolio_sharpe": risk["sharpe"],
        "portfolio_sortino": risk["sortino"],
        "portfolio_annualized_vol": risk["annualized_volatility"],
        "portfolio_max_drawdown": risk["max_drawdown"],
        "portfolio_information_ratio_vs_spy": risk["information_ratio"],
        "spy_daily_sharpe": risk["benchmark_sharpe"],
        "spy_max_drawdown": risk["benchmark_max_drawdown"],
    }
