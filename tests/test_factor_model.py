"""DB-free tests for the calendar time factor regression tools."""
import numpy as np
import pandas as pd
import pytest

from ml_core.factor_model import (
    REGRESSION_SPECS,
    aggregate_monthly_sums,
    build_calendar_time_returns,
    default_newey_west_lags,
    funded_returns_during_strategy,
    load_factor_series,
    newey_west_ols,
    parse_french_daily_csv,
    run_factor_regressions,
)


FACTORS_FIXTURE = """This file was created by CMPT_ME_BEME_RETS using the 202606 CRSP database.
The 1-month TBill return is from Ibbotson and Associates, Inc.

,Mkt-RF,SMB,HML,RF
20200102,  1.00, 0.50, -0.25, 0.01
20200103, -2.00, 0.10, 0.30, 0.01
20200106,-99.99, 0.20, 0.10, 0.01

 Annual Factors: January-December
,Mkt-RF,SMB,HML,RF
2020, 23.66, 12.5, -46.5, 0.45
"""

MOMENTUM_FIXTURE = """Missing data are indicated by -99.99 or -999.

,Mom
20200102,  0.40
20200103, -0.80
20200106,  0.20
"""


# --- parser -----------------------------------------------------------------

def test_parser_reads_daily_rows_and_skips_annual_block(tmp_path):
    path = tmp_path / "factors.csv"
    path.write_text(FACTORS_FIXTURE, encoding="utf-8")
    frame = parse_french_daily_csv(path, ("Mkt-RF", "SMB", "HML", "RF"))
    assert list(frame.index) == list(
        pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-06"])
    )
    assert frame.loc["2020-01-02", "Mkt-RF"] == pytest.approx(0.01)
    assert frame.loc["2020-01-03", "HML"] == pytest.approx(0.003)
    assert np.isnan(frame.loc["2020-01-06", "Mkt-RF"])  # -99.99 missing code
    # The four digit annual rows must not appear.
    assert len(frame) == 3


def test_parser_rejects_unexpected_header(tmp_path):
    path = tmp_path / "factors.csv"
    path.write_text(FACTORS_FIXTURE, encoding="utf-8")
    with pytest.raises(ValueError, match="unexpected columns"):
        parse_french_daily_csv(path, ("SMB", "HML"))


def test_load_factor_series_joins_and_drops_missing(tmp_path):
    factors_path = tmp_path / "factors.csv"
    momentum_path = tmp_path / "momentum.csv"
    factors_path.write_text(FACTORS_FIXTURE, encoding="utf-8")
    momentum_path.write_text(MOMENTUM_FIXTURE, encoding="utf-8")
    joined = load_factor_series(factors_path, momentum_path)
    assert list(joined.columns) == ["mkt_rf", "smb", "hml", "rf", "mom"]
    # 2020-01-06 is dropped because Mkt-RF is a missing code there.
    assert len(joined) == 2
    assert joined.loc["2020-01-03", "mom"] == pytest.approx(-0.008)


# --- calendar time construction ---------------------------------------------

def _price_series(start: str, closes: list[float]) -> pd.Series:
    index = pd.bdate_range(start, periods=len(closes))
    return pd.Series(closes, index=index, dtype=float)


def test_calendar_time_equal_weight_and_next_close_entry():
    lookup = {
        ("historical", "AAA"): _price_series(
            "2024-01-01", [100, 110, 121, 133.1]
        ),
        ("historical", "BBB"): _price_series("2024-01-01", [50, 50, 60, 66]),
    }
    selected = pd.DataFrame(
        {
            "entry_date": [pd.Timestamp("2024-01-01")] * 2,
            "price_key": [("historical", "AAA"), ("historical", "BBB")],
        }
    )
    returns, active, stats = build_calendar_time_returns(
        selected, lookup, hold_days=2
    )
    # Entry at the first close AFTER 2024-01-01 -> 2024-01-02.
    # 2024-01-03: AAA 121/110-1 = 10%, BBB 60/50-1 = 20% -> mean 15%.
    # Both earn 10% on 2024-01-04.
    assert list(returns.index) == list(
        pd.to_datetime(["2024-01-03", "2024-01-04"])
    )
    assert returns.to_numpy() == pytest.approx([0.15, 0.10])
    assert active.iloc[0] == 2
    assert stats["picks_used"] == 2
    assert stats["picks_skipped_incomplete_hold"] == 0


def test_calendar_time_skips_missing_prices_and_requires_output():
    lookup = {
        ("historical", "AAA"): _price_series(
            "2024-01-01", [100, 105, 110, 115]
        )
    }
    selected = pd.DataFrame(
        {
            "entry_date": [pd.Timestamp("2024-01-01"), pd.Timestamp("2024-01-01")],
            "price_key": [("historical", "AAA"), ("historical", "ZZZ")],
        }
    )
    returns, _active, stats = build_calendar_time_returns(
        selected, lookup, hold_days=2
    )
    assert stats["picks_used"] == 1
    assert stats["picks_skipped_no_prices"] == 1
    assert len(returns) == 2

    with pytest.raises(ValueError, match="no calendar time returns"):
        build_calendar_time_returns(
            pd.DataFrame(
                {
                    "entry_date": [pd.Timestamp("2024-01-01")],
                    "price_key": [("historical", "ZZZ")],
                }
            ),
            lookup,
            hold_days=2,
        )


def test_calendar_time_skips_incomplete_holds():
    lookup = {
        ("historical", "SHORT"): _price_series("2024-01-01", [100, 101, 102]),
        ("historical", "FULL"): _price_series(
            "2024-01-01", [100, 101, 102, 103]
        ),
    }
    selected = pd.DataFrame(
        {
            "entry_date": [pd.Timestamp("2024-01-01")] * 2,
            "price_key": [
                ("historical", "SHORT"),
                ("historical", "FULL"),
            ],
        }
    )
    _returns, _active, stats = build_calendar_time_returns(
        selected, lookup, hold_days=2
    )
    assert stats["picks_used"] == 1
    assert stats["picks_skipped_incomplete_hold"] == 1


def test_funded_returns_trim_loading_buffer_and_include_final_sale():
    dates = pd.bdate_range("2024-01-01", periods=7)
    equity = pd.DataFrame(
        {
            "date": dates,
            "equity": [100.0, 100.0, 101.0, 103.0, 105.0, 105.0, 105.0],
            "open_positions": [0, 1, 1, 1, 0, 0, 0],
        }
    )
    returns = funded_returns_during_strategy(equity)
    assert list(returns.index) == list(dates[2:5])
    assert returns.to_numpy() == pytest.approx(
        [101.0 / 100.0 - 1.0, 103.0 / 101.0 - 1.0, 105.0 / 103.0 - 1.0]
    )


def test_funded_returns_requires_final_sale_row():
    equity = pd.DataFrame(
        {
            "date": pd.bdate_range("2024-01-01", periods=3),
            "equity": [100.0, 101.0, 102.0],
            "open_positions": [0, 1, 1],
        }
    )
    with pytest.raises(ValueError, match="final sale"):
        funded_returns_during_strategy(equity)


# --- regression mathematics ---------------------------------------------------

def test_default_newey_west_lags_rule():
    assert default_newey_west_lags(100) == 4
    assert default_newey_west_lags(1500) == 7


def test_newey_west_ols_recovers_exact_coefficients_without_noise():
    rng = np.random.default_rng(7)
    x_values = rng.normal(size=200)
    x = np.column_stack([np.ones(200), x_values])
    y = 0.5 + 2.0 * x_values
    fit = newey_west_ols(y, x, lags=5)
    assert fit["beta"][0] == pytest.approx(0.5)
    assert fit["beta"][1] == pytest.approx(2.0)
    assert fit["r_squared"] == pytest.approx(1.0)


def test_newey_west_covariance_matches_direct_computation():
    rng = np.random.default_rng(11)
    nobs, lags = 60, 3
    x = np.column_stack([np.ones(nobs), rng.normal(size=nobs)])
    y = 1.0 + 0.5 * x[:, 1] + rng.normal(size=nobs)
    fit = newey_west_ols(y, x, lags=lags)

    beta = np.linalg.solve(x.T @ x, x.T @ y)
    residuals = y - x @ beta
    scores = x * residuals[:, None]
    meat = np.zeros((2, 2))
    for lag in range(-lags, lags + 1):
        weight = 1.0 - abs(lag) / (lags + 1.0)
        for t in range(nobs):
            s = t - lag
            if 0 <= s < nobs:
                meat += weight * np.outer(scores[t], scores[s])
    bread = np.linalg.inv(x.T @ x)
    expected_cov = bread @ meat @ bread * (nobs / (nobs - 2))
    assert fit["se"] == pytest.approx(np.sqrt(np.diag(expected_cov)))


def test_run_factor_regressions_recovers_known_alpha_and_betas():
    rng = np.random.default_rng(3)
    index = pd.bdate_range("2020-01-01", periods=300)
    factors = pd.DataFrame(
        {
            "mkt_rf": rng.normal(0.0004, 0.01, len(index)),
            "smb": rng.normal(0.0, 0.005, len(index)),
            "hml": rng.normal(0.0, 0.005, len(index)),
            "rf": np.full(len(index), 0.0001),
            "mom": rng.normal(0.0, 0.006, len(index)),
        },
        index=index,
    )
    alpha = 0.0005
    returns = (
        factors["rf"]
        + alpha
        + 0.8 * factors["mkt_rf"]
        + 0.2 * factors["smb"]
        - 0.1 * factors["hml"]
        + 0.3 * factors["mom"]
    )
    summary = run_factor_regressions(
        returns, factors, series_label="synthetic", window_label="all"
    )
    assert set(summary["specification"]) == set(REGRESSION_SPECS)
    carhart = summary[summary["specification"].eq("carhart")].iloc[0]
    assert carhart["alpha_per_period"] == pytest.approx(alpha, abs=1e-12)
    assert carhart["alpha_annualized"] == pytest.approx(alpha * 252, abs=1e-9)
    assert carhart["beta_mkt_rf"] == pytest.approx(0.8, abs=1e-9)
    assert carhart["beta_mom"] == pytest.approx(0.3, abs=1e-9)
    assert carhart["r_squared"] == pytest.approx(1.0)
    # CAPM omits SMB/HML/MOM, so its alpha differs and its columns are absent.
    capm = summary[summary["specification"].eq("capm")].iloc[0]
    assert np.isnan(capm.get("beta_smb", np.nan))


def test_aggregate_monthly_sums_sums_and_drops_short_months():
    index = pd.DatetimeIndex(
        list(pd.bdate_range("2024-01-01", periods=10))
        + [pd.Timestamp("2024-02-01")]
    )
    factors = pd.DataFrame(
        {
            "mkt_rf": 0.01,
            "smb": 0.001,
            "hml": 0.0,
            "rf": 0.0001,
            "mom": 0.002,
        },
        index=index,
    )
    returns = pd.Series(0.002, index=index, name="portfolio_return")
    monthly_returns, monthly_factors = aggregate_monthly_sums(returns, factors)
    # February has one day only and is dropped by the five day minimum.
    assert len(monthly_returns) == 1
    assert monthly_returns.iloc[0] == pytest.approx(0.02)
    assert monthly_factors["mkt_rf"].iloc[0] == pytest.approx(0.10)
