import numpy as np
import pandas as pd

import base64

from portfolio_notional_sizing_curve import (
    SIZING_GRID,
    attach_sizing_metadata,
    build_notional_intents,
    dense_sizing_grid,
    model_name_for_variant,
    render_curve_svg,
    render_html,
)


def _selected() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "entry_date": pd.to_datetime(["2024-01-03", "2024-01-04"]),
            "score": [0.91, 0.96],
            "band": ["q90_95", "q95_plus"],
            "test_year": [2024, 2024],
            "row_source": ["historical", "historical"],
            "ticker_normalized": ["AAA", "BBB"],
        }
    )


def test_fixed_grid_contains_requested_and_historical_ticket_pairs():
    amounts = [(q90, q95) for _name, _multiplier, q90, q95 in SIZING_GRID]
    assert amounts == [
        (125.0, 250.0),
        (250.0, 500.0),
        (375.0, 750.0),
        (500.0, 1000.0),
        (750.0, 1500.0),
    ]


def test_build_notional_intents_changes_only_ticket_amounts():
    intents = build_notional_intents(_selected())
    assert len(intents) == 2 * len(SIZING_GRID)
    expected = {
        name: [q90, q95]
        for name, _multiplier, q90, q95 in SIZING_GRID
    }
    for sizing, group in intents.groupby("sizing", sort=False):
        assert group["notional"].tolist() == expected[sizing]
        assert group["intent_id"].tolist() == [0, 1]
        assert group["price_key"].tolist() == [
            ("historical", "AAA"),
            ("historical", "BBB"),
        ]


def test_baseline_variant_uses_plain_gnb_model_name():
    model = model_name_for_variant("baseline")
    intents = build_notional_intents(_selected(), model=model)

    assert model == "gaussian_nb"
    assert set(intents["model"]) == {"gaussian_nb"}
    assert all(value.startswith("gaussian_nb__") for value in intents["setup"])


def test_attach_metadata_uses_registered_order():
    frame = pd.DataFrame(
        {
            "sizing": ["tripled_750_1500", "half_125_250"],
            "test_year": [2024, 2024],
        }
    )
    result = attach_sizing_metadata(frame)
    assert result["multiplier"].tolist() == [0.5, 3.0]
    assert result["q90_notional"].tolist() == [125.0, 750.0]


def test_svg_contains_every_ticket_pair_and_no_nonfinite_values():
    rows = []
    for name, multiplier, q90, q95 in SIZING_GRID:
        rows.append(
            {
                "sizing": name,
                "multiplier": multiplier,
                "q90_notional": q90,
                "q95_notional": q95,
                "mean_excess": 0.01 * multiplier,
                "confidence_95_low_unadjusted": -0.01,
                "confidence_95_high_unadjusted": 0.03 * multiplier,
                "mean_captured_signal_share": 1.0 / multiplier
                if multiplier >= 1
                else 1.0,
            }
        )
    svg = render_curve_svg(pd.DataFrame(rows))
    for _name, _multiplier, q90, q95 in SIZING_GRID:
        assert f"{int(q90)}/{int(q95)}" in svg
    assert "nan" not in svg.lower()
    assert "inf" not in svg.lower()


def test_dense_grid_has_requested_count_endpoints_and_two_to_one_pairs():
    grid = dense_sizing_grid(
        points=25,
        min_q90_notional=125.0,
        max_q90_notional=1000.0,
    )
    assert len(grid) == 25
    assert grid[0][2:] == (125.0, 250.0)
    assert grid[-1][2:] == (1000.0, 2000.0)
    q90_values = {q90 for _name, _multiplier, q90, _q95 in grid}
    assert len(q90_values) == 25
    assert {125.0, 250.0, 375.0, 500.0, 750.0, 1000.0}.issubset(
        q90_values
    )
    assert all(
        np.isclose(q95, 2.0 * q90)
        for _name, _multiplier, q90, q95 in grid
    )


def test_dense_svg_uses_line_layout_and_marks_observed_maximum():
    grid = dense_sizing_grid(
        points=25,
        min_q90_notional=125.0,
        max_q90_notional=1000.0,
    )
    rows = []
    for name, multiplier, q90, q95 in grid:
        rows.append(
            {
                "sizing": name,
                "multiplier": multiplier,
                "q90_notional": q90,
                "q95_notional": q95,
                "mean_excess": 0.04 * np.sin(multiplier) + 0.10,
                "confidence_95_low_unadjusted": 0.02,
                "confidence_95_high_unadjusted": 0.18,
                "mean_captured_signal_share": max(
                    0.2, 1.0 - multiplier / 5.0
                ),
            }
        )
    svg = render_curve_svg(pd.DataFrame(rows))
    assert "Observed maximum" in svg
    assert "<polygon" in svg
    assert svg.count("<circle") == 50
    assert "nan" not in svg.lower()
    assert "inf" not in svg.lower()


def _single_row(columns: list[str]) -> pd.DataFrame:
    return pd.DataFrame([{column: 0.1 for column in columns}])


def test_render_html_embeds_curve_inline_without_external_file():
    # The page must be self contained: the chart is a base64 data URI, never an
    # external <img src="....svg"> that renders blank in sandboxed viewers.
    summary = _single_row([
        "q90_notional", "q95_notional", "multiplier", "years", "signals",
        "mean_profit_eur", "mean_return", "median_return", "mean_spy",
        "mean_excess", "positive_excess_years", "mean_sharpe", "worst_drawdown",
        "fills", "cash_drops", "captured_signal_share", "mean_open_positions",
    ])
    statistics = _single_row([
        "q90_notional", "q95_notional", "n_years", "mean_excess",
        "median_excess", "annual_excess_standard_deviation",
        "annual_excess_standard_error", "t_statistic_unadjusted",
        "p_value_two_sided_unadjusted", "confidence_95_low_unadjusted",
        "confidence_95_high_unadjusted",
    ])
    yearly = _single_row([
        "test_year", "q90_notional", "q95_notional", "signals", "profit_eur",
        "portfolio_return", "spy_monthly_dca_return", "excess_vs_monthly_spy",
        "sharpe", "max_drawdown", "fills", "cash_drops",
        "captured_signal_share", "avg_open_positions",
    ])
    svg = '<svg xmlns="http://www.w3.org/2000/svg"><rect width="1" height="1"/></svg>'

    page = render_html(yearly, summary, statistics, svg)

    assert "data:image/svg+xml;base64," in page
    assert 'src="notional_sizing_curve.svg"' not in page
    expected = base64.b64encode(svg.encode("utf-8")).decode("ascii")
    assert expected in page
