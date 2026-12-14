import numpy as np
import pandas as pd
from types import SimpleNamespace

import portfolio_idle_hold_extension as module
from portfolio_idle_hold_extension import (
    ARMS,
    build_experiment_intents,
    fetch_spy_extension,
    merge_spy_extension,
    paired_dynamic_effect,
    required_calendar_end,
    render_svg,
    run_year_arms,
    spy_calendar_through_exit,
    summarize,
)


def _selected() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "entry_date": pd.to_datetime(["2022-01-02", "2022-02-01"]),
            "score": [0.91, 0.96],
            "band": ["q90_95", "q95_plus"],
            "test_year": [2022, 2022],
            "row_source": ["historical", "historical"],
            "ticker_normalized": ["AAA", "BBB"],
        }
    )


def test_experiment_intents_use_headline_ticket_amounts():
    intents = build_experiment_intents(_selected())
    assert intents["notional"].tolist() == [500.0, 1000.0]
    assert intents["intent_id"].tolist() == [0, 1]
    assert intents["price_key"].tolist() == [
        ("historical", "AAA"),
        ("historical", "BBB"),
    ]


def test_year_comparison_changes_only_capacity_and_holding_rule():
    calendar = pd.DatetimeIndex(pd.bdate_range("2022-01-03", periods=90))
    key = ("historical", "AAA")
    lookup = {
        key: pd.Series(np.linspace(100.0, 140.0, len(calendar)), index=calendar)
    }
    intents = pd.DataFrame(
        {
            "entry_date": [calendar[0] - pd.Timedelta(days=1)],
            "score": [0.91],
            "notional": [500.0],
            "price_key": [key],
            "intent_id": [1],
        }
    )
    spy = pd.Series(np.linspace(400.0, 410.0, len(calendar)), index=calendar)

    yearly, equity = run_year_arms(
        intents,
        lookup,
        calendar,
        spy,
        test_year=2022,
        capital=12_000.0,
        spy_dca_return=0.01,
    )

    assert yearly["arm"].tolist() == [config["arm"] for config in ARMS]
    fixed = yearly[yearly["arm"].eq("fixed_20_queue_5")].iloc[0]
    dynamic = yearly[
        yearly["arm"].eq("idle_extend_20_to_50_queue_5")
    ].iloc[0]
    assert fixed["mean_actual_hold_sessions"] == 20
    assert dynamic["mean_actual_hold_sessions"] == 50
    assert dynamic["hold_extensions"] == 6
    assert dynamic["ending_open_positions"] == 0
    assert set(equity["arm"]) == {config["arm"] for config in ARMS}


def test_required_calendar_end_covers_queue_plus_maximum_hold():
    calendar = pd.DatetimeIndex(pd.bdate_range("2022-01-03", periods=90))
    key = ("historical", "AAA")
    intents = pd.DataFrame(
        {
            "entry_date": [calendar[0] - pd.Timedelta(days=1)],
            "price_key": [key],
        }
    )
    lookup = {key: pd.Series(100.0, index=calendar)}
    assert required_calendar_end(intents, lookup) == calendar[55]


def test_spy_calendar_uses_first_real_session_after_required_exit():
    spy_index = pd.to_datetime(["2022-01-03", "2022-01-04", "2022-01-06"])
    spy = pd.Series([100.0, 101.0, 102.0], index=spy_index)
    result = spy_calendar_through_exit(spy, pd.Timestamp("2022-01-05"))
    assert result.index[-1] == pd.Timestamp("2022-01-06")


def test_spy_calendar_fails_when_prices_end_before_required_exit():
    spy = pd.Series(
        [100.0, 101.0],
        index=pd.to_datetime(["2022-01-03", "2022-01-04"]),
    )
    with np.testing.assert_raises_regex(ValueError, "ends before"):
        spy_calendar_through_exit(spy, pd.Timestamp("2022-01-05"))


def test_spy_extension_validates_overlap_and_adds_later_sessions():
    existing_index = pd.bdate_range("2022-01-03", periods=8)
    fetched_index = pd.bdate_range("2022-01-06", periods=10)
    existing = pd.Series(np.linspace(100.0, 107.0, 8), index=existing_index)
    fetched = pd.Series(
        [
            float(existing.loc[day])
            if day in existing.index
            else 108.0 + offset
            for offset, day in enumerate(fetched_index)
        ],
        index=fetched_index,
    )

    result, metadata = merge_spy_extension(
        existing,
        fetched,
        required_exit_date=fetched_index[-1],
    )

    assert result.index[-1] == fetched_index[-1]
    assert metadata["overlap_sessions"] == 5
    assert metadata["new_rows_in_memory"] == 5
    assert metadata["max_overlap_relative_difference"] == 0.0


def test_spy_extension_rejects_different_price_convention():
    existing_index = pd.bdate_range("2022-01-03", periods=8)
    fetched_index = pd.bdate_range("2022-01-06", periods=10)
    existing = pd.Series(100.0, index=existing_index)
    fetched = pd.Series(90.0, index=fetched_index)

    with np.testing.assert_raises_regex(ValueError, "convention check"):
        merge_spy_extension(
            existing,
            fetched,
            required_exit_date=fetched_index[-1],
        )


def test_spy_extension_still_fails_without_required_later_session():
    existing_index = pd.bdate_range("2022-01-03", periods=8)
    fetched_index = pd.bdate_range("2022-01-06", periods=5)
    existing = pd.Series(100.0, index=existing_index)
    fetched = pd.Series(100.0, index=fetched_index)

    with np.testing.assert_raises_regex(ValueError, "ends before"):
        merge_spy_extension(
            existing,
            fetched,
            required_exit_date=pd.Timestamp("2022-02-01"),
        )


def test_spy_extension_fetches_yahoo_and_validates_overlap(monkeypatch):
    existing_index = pd.bdate_range("2022-01-03", periods=8)
    existing = pd.Series(np.linspace(100.0, 107.0, 8), index=existing_index)
    fetched_index = pd.bdate_range(existing_index[-5], periods=10)

    class MatchingYahoo:
        def __init__(self, **kwargs):
            pass

        def fetch_prices_daily(self, symbol, start_date, end_date):
            return [
                SimpleNamespace(
                    date=day.strftime("%Y-%m-%d"),
                    close=(
                        float(existing.loc[day])
                        if day in existing.index
                        else 108.0 + offset
                    ),
                )
                for offset, day in enumerate(fetched_index)
            ]

    monkeypatch.setattr(module, "YahooFinanceProvider", MatchingYahoo)
    result, metadata = fetch_spy_extension(
        existing,
        required_exit_date=fetched_index[-1],
    )

    assert result.index[-1] == fetched_index[-1]
    assert metadata["provider"] == "yahoo"


def test_summary_pairing_and_svg_have_expected_arms():
    rows = []
    for year in (2020, 2021):
        for index, config in enumerate(ARMS):
            rows.append(
                {
                    "test_year": year,
                    "arm": config["arm"],
                    "arm_label": config["label"],
                    "signals": 10,
                    "fills": 8 - index,
                    "cash_drops": 2 + index,
                    "queue_fills": index,
                    "captured_signal_share": (8 - index) / 10,
                    "mean_actual_hold_sessions": 20 + index * 5,
                    "extended_fill_share": 0.0 if index < 2 else 0.5,
                    "hold_extensions": index,
                    "exits_for_waiting_orders": index,
                    "exits_at_max_hold": index,
                    "profit_eur": 100.0 + 10 * index,
                    "portfolio_return": 0.02 + 0.01 * index,
                    "spy_monthly_dca_return": 0.01,
                    "excess_vs_monthly_spy": 0.01 + 0.01 * index,
                    "sharpe": 0.5 + index,
                    "information_ratio": 0.1 + index,
                    "max_drawdown": -0.05 - 0.01 * index,
                    "avg_open_positions": 2.0 + index,
                    "ending_open_positions": 0,
                }
            )
    yearly = pd.DataFrame(rows)
    summary = summarize(yearly, complete_through_year=2021)
    paired = paired_dynamic_effect(yearly, complete_through_year=2021)
    svg = render_svg(yearly, complete_through_year=2021)

    assert len(summary) == len(ARMS)
    assert np.allclose(paired["delta_portfolio_return"], 0.01)
    assert "Idle extension, 20 to 50" in svg
    assert "nan" not in svg.lower()
    assert "inf" not in svg.lower()
