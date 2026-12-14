import numpy as np
import pandas as pd

from portfolio_month_contribution_analysis import (
    P90_NOTIONAL,
    P95_NOTIONAL,
    analyze_year_months,
    attach_intent_metadata,
    summarize_months,
)


def _series(values):
    dates = pd.bdate_range("2024-01-02", periods=len(values))
    return pd.Series(values, index=dates, dtype=float)


def test_month_contributions_reproduce_full_portfolio_return():
    prices = {
        ("historical", "WIN"): _series([10.0] * 2 + [11.0] * 21),
        ("historical", "LOSE"): _series([10.0] * 2 + [9.0] * 21),
    }
    intents = pd.DataFrame(
        {
            "intent_id": [0, 1],
            "filed_month": [1, 12],
            "entry_date": [pd.Timestamp("2024-01-02")] * 2,
            "score": [0.9, 0.8],
            "notional": [100.0, 100.0],
            "price_key": [("historical", "WIN"), ("historical", "LOSE")],
        }
    )
    calendar = prices[("historical", "WIN")].index
    monthly, yearly = analyze_year_months(
        intents,
        prices,
        calendar,
        test_year=2024,
        capital=1000.0,
    )
    assert np.isclose(monthly["direct_return_contribution"].sum(), 0.0)
    assert np.isclose(yearly["portfolio_return"], 0.0)
    assert monthly.loc[monthly["filed_month"] == 1, "direct_pnl_eur"].iloc[0] > 0
    assert monthly.loc[monthly["filed_month"] == 12, "direct_pnl_eur"].iloc[0] < 0


def test_leave_one_month_out_effect_has_expected_direction():
    prices = {
        ("historical", "WIN"): _series([10.0] * 2 + [12.0] * 21),
        ("historical", "LOSE"): _series([10.0] * 2 + [8.0] * 21),
    }
    intents = pd.DataFrame(
        {
            "intent_id": [0, 1],
            "filed_month": [1, 12],
            "entry_date": [pd.Timestamp("2024-01-02")] * 2,
            "score": [0.9, 0.8],
            "notional": [100.0, 100.0],
            "price_key": [("historical", "WIN"), ("historical", "LOSE")],
        }
    )
    monthly, _ = analyze_year_months(
        intents,
        prices,
        prices[("historical", "WIN")].index,
        test_year=2024,
        capital=1000.0,
    )
    jan = monthly.loc[monthly["filed_month"] == 1].iloc[0]
    dec = monthly.loc[monthly["filed_month"] == 12].iloc[0]
    assert jan["leave_one_month_out_effect"] > 0
    assert dec["leave_one_month_out_effect"] < 0
    assert monthly.loc[monthly["filed_month"] == 6, "signals"].iloc[0] == 0


def test_summary_includes_zero_months_in_every_complete_year():
    rows = []
    for year in (2023, 2024, 2026):
        for month in range(1, 13):
            rows.append(
                {
                    "test_year": year,
                    "filed_month": month,
                    "month": "Dec" if month == 12 else str(month),
                    "signals": int(month == 12),
                    "full_book_fills": int(month == 12),
                    "direct_pnl_eur": 10.0 if month == 12 else 0.0,
                    "direct_return_contribution": 0.01 if month == 12 else 0.0,
                    "leave_one_month_out_effect": 0.01 if month == 12 else 0.0,
                    "replacement_fill_change": 0,
                }
            )
    summary = summarize_months(
        pd.DataFrame(rows), complete_through_year=2024
    )
    assert set(summary["years"]) == {2}
    december = summary.loc[summary["filed_month"] == 12].iloc[0]
    assert december["signals"] == 2
    assert np.isclose(december["mean_direct_pnl_eur"], 10.0)


def test_attach_intent_metadata_preserves_filing_month():
    selected = pd.DataFrame(
        {
            "entry_date": pd.to_datetime(["2024-01-03", "2024-12-03"]),
            "filed_date": ["2024-01-02", "2024-12-02"],
            "score": [0.91, 0.96],
            "band": ["q90_95", "q95_plus"],
            "test_year": [2024, 2024],
            "row_source": ["historical", "historical"],
            "ticker_normalized": ["AAA", "BBB"],
        }
    )
    intents = attach_intent_metadata(selected)
    assert intents["filed_month"].tolist() == [1, 12]
    assert intents["notional"].tolist() == [P90_NOTIONAL, P95_NOTIONAL]
    assert intents["intent_id"].tolist() == [0, 1]


def test_attach_intent_metadata_accepts_final_ticket_sizes():
    selected = pd.DataFrame(
        {
            "entry_date": pd.to_datetime(["2024-01-03", "2024-01-04"]),
            "filed_date": ["2024-01-02", "2024-01-03"],
            "score": [0.91, 0.96],
            "band": ["q90_95", "q95_plus"],
            "test_year": [2024, 2024],
            "row_source": ["historical", "historical"],
            "ticker_normalized": ["AAA", "BBB"],
        }
    )

    intents = attach_intent_metadata(
        selected,
        p90_notional=500.0,
        p95_notional=1000.0,
    )

    assert intents["notional"].tolist() == [500.0, 1000.0]
