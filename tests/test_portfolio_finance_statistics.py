import numpy as np
import pandas as pd
from scipy import stats

from portfolio_finance_statistics import calculate_statistics


def _yearly() -> pd.DataFrame:
    rows = []
    for year, excess in zip(
        range(2020, 2027),
        [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 9.0],
        strict=True,
    ):
        rows.append(
            {
                "test_year": year,
                "model": "gaussian_nb",
                "sizing": "doubled_500_1000",
                "portfolio_return": excess + 0.10,
                "spy_monthly_dca_return": 0.10,
                "excess_vs_monthly_spy": excess,
                "sharpe": 1.2,
                "max_drawdown": -0.2,
                "fills": 10,
                "captured_signal_share": 0.5,
            }
        )
    return pd.DataFrame(rows)


def test_statistics_match_one_sample_t_calculation_and_exclude_partial_year():
    result = calculate_statistics(_yearly(), complete_through_year=2025).iloc[0]
    values = np.array([0.01, 0.02, 0.03, 0.04, 0.05, 0.06])
    expected = stats.ttest_1samp(values, popmean=0.0)

    assert result["n_years"] == 6
    assert result["last_year"] == 2025
    assert np.isclose(result["mean_excess"], values.mean())
    assert np.isclose(result["t_statistic_unadjusted"], expected.statistic)
    assert np.isclose(
        result["p_value_two_sided_unadjusted"], expected.pvalue
    )
    assert result["positive_excess_years"] == 6


def test_missing_required_columns_are_rejected():
    try:
        calculate_statistics(_yearly().drop(columns=["fills"]))
    except ValueError as exc:
        assert "fills" in str(exc)
    else:
        raise AssertionError("expected ValueError")
