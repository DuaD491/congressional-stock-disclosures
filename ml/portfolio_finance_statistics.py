"""Calculate annual finance statistics for the final portfolio comparison.

By default this reads the archived final model-comparison portfolio output in
``results/proposed_gnb_main_20260807/portfolio_yearly.csv``. It also accepts
the earlier sizing-grid schema when an explicit input is supplied.

The input was produced from the clean canonical event tables, official Cboe
VIX, and the active exact trade size and sector unknown feature variant. This
driver does not train a model. It summarizes the requested fixed model over
complete years and writes a new result artifact.

The t statistic and confidence interval are unadjusted. They use six annual
excess returns and do not correct for overlapping trades, retrospective model
search, or retrospective sizing choice.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


DEFAULT_INPUT = Path("results/proposed_gnb_main_20260807/portfolio_yearly.csv")
DEFAULT_MODEL = "gaussian_nb"
DEFAULT_COMPLETE_THROUGH_YEAR = 2025
REQUIRED_COLUMNS = {
    "test_year",
    "model",
    "portfolio_return",
    "spy_monthly_dca_return",
    "excess_vs_monthly_spy",
    "sharpe",
    "max_drawdown",
    "fills",
    "captured_signal_share",
}


def calculate_statistics(
    yearly: pd.DataFrame,
    *,
    model: str = DEFAULT_MODEL,
    complete_through_year: int = DEFAULT_COMPLETE_THROUGH_YEAR,
) -> pd.DataFrame:
    """Return annual excess statistics for each sizing rule."""
    yearly = yearly.copy()
    if "sizing" not in yearly.columns:
        if "threshold_method" not in yearly.columns:
            raise ValueError("input requires a sizing or threshold_method column")
        yearly["sizing"] = yearly["threshold_method"]

    missing = REQUIRED_COLUMNS.difference(yearly.columns)
    if missing:
        raise ValueError(f"missing required columns: {sorted(missing)}")
    selected = yearly[
        yearly["model"].eq(model)
        & yearly["test_year"].le(complete_through_year)
    ].copy()
    if selected.empty:
        raise ValueError("no complete-year rows for requested model")
    selected["excess_vs_monthly_spy"] = pd.to_numeric(
        selected["excess_vs_monthly_spy"], errors="raise"
    )
    if not np.isfinite(selected["excess_vs_monthly_spy"]).all():
        raise ValueError("annual excess returns must be finite")

    rows: list[dict[str, object]] = []
    for sizing, group in selected.groupby("sizing", sort=True):
        group = group.sort_values("test_year")
        years = group["test_year"].astype(int)
        if years.duplicated().any():
            raise ValueError(f"duplicate annual row for sizing {sizing}")
        values = group["excess_vs_monthly_spy"].to_numpy(dtype=float)
        n_years = len(values)
        if n_years < 2:
            raise ValueError("at least two complete years are required")
        mean = float(np.mean(values))
        standard_deviation = float(np.std(values, ddof=1))
        standard_error = standard_deviation / np.sqrt(n_years)
        t_statistic = mean / standard_error
        confidence_low, confidence_high = stats.t.interval(
            0.95,
            df=n_years - 1,
            loc=mean,
            scale=standard_error,
        )
        p_value = float(
            2.0 * stats.t.sf(abs(t_statistic), df=n_years - 1)
        )
        rows.append(
            {
                "model": model,
                "sizing": sizing,
                "first_year": int(years.min()),
                "last_year": int(years.max()),
                "n_years": n_years,
                "mean_portfolio_return": float(
                    group["portfolio_return"].mean()
                ),
                "mean_spy_monthly_dca_return": float(
                    group["spy_monthly_dca_return"].mean()
                ),
                "mean_excess": mean,
                "median_excess": float(np.median(values)),
                "annual_excess_standard_deviation": standard_deviation,
                "annual_excess_standard_error": standard_error,
                "t_statistic_unadjusted": float(t_statistic),
                "p_value_two_sided_unadjusted": p_value,
                "confidence_95_low_unadjusted": float(confidence_low),
                "confidence_95_high_unadjusted": float(confidence_high),
                "positive_excess_years": int(np.sum(values > 0)),
                "mean_sharpe": float(group["sharpe"].mean()),
                "worst_drawdown": float(group["max_drawdown"].min()),
                "fills": int(group["fills"].sum()),
                "mean_captured_signal_share": float(
                    group["captured_signal_share"].mean()
                ),
            }
        )
    return pd.DataFrame(rows)


def _display_table(statistics: pd.DataFrame) -> str:
    display = statistics[
        [
            "sizing",
            "n_years",
            "mean_portfolio_return",
            "mean_spy_monthly_dca_return",
            "mean_excess",
            "median_excess",
            "annual_excess_standard_deviation",
            "t_statistic_unadjusted",
            "p_value_two_sided_unadjusted",
            "confidence_95_low_unadjusted",
            "confidence_95_high_unadjusted",
            "positive_excess_years",
            "mean_sharpe",
            "worst_drawdown",
            "fills",
            "mean_captured_signal_share",
        ]
    ].copy()
    for column in [
        "mean_portfolio_return",
        "mean_spy_monthly_dca_return",
        "mean_excess",
        "median_excess",
        "annual_excess_standard_deviation",
        "confidence_95_low_unadjusted",
        "confidence_95_high_unadjusted",
        "worst_drawdown",
        "mean_captured_signal_share",
    ]:
        display[column] = display[column].map(lambda value: f"{value:.2%}")
    for column in [
        "t_statistic_unadjusted",
        "p_value_two_sided_unadjusted",
        "mean_sharpe",
    ]:
        display[column] = display[column].map(lambda value: f"{value:.3f}")
    return display.to_html(index=False, border=0, escape=True)


def render_html(
    statistics: pd.DataFrame,
    yearly: pd.DataFrame,
    *,
    input_path: Path,
    model: str = DEFAULT_MODEL,
    complete_through_year: int = DEFAULT_COMPLETE_THROUGH_YEAR,
) -> str:
    """Return a plain language HTML interpretation page."""
    generated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    yearly = yearly.copy()
    if "sizing" not in yearly.columns and "threshold_method" in yearly.columns:
        yearly["sizing"] = yearly["threshold_method"]
    model_yearly = yearly[
        yearly["model"].eq(model)
        & yearly["test_year"].le(complete_through_year)
    ][
        [
            "test_year",
            "sizing",
            "portfolio_return",
            "spy_monthly_dca_return",
            "excess_vs_monthly_spy",
        ]
    ].copy()
    for column in [
        "portfolio_return",
        "spy_monthly_dca_return",
        "excess_vs_monthly_spy",
    ]:
        model_yearly[column] = model_yearly[column].map(
            lambda value: f"{value:.2%}"
        )
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>Final portfolio finance statistics</title>
<style>
body{{font-family:Arial,sans-serif;background:#f4f6f8;color:#10233f;margin:0}}
main{{max-width:1500px;margin:auto;padding:30px}} section{{background:#fff;
border:1px solid #d7e0e8;padding:20px;margin:18px 0}} p,li{{line-height:1.5}}
.note{{border-left:5px solid #13795b;background:#eaf6f1;padding:13px 17px}}
.warn{{border-left-color:#b66b00;background:#fff4df}} table{{width:100%;
border-collapse:collapse;font-size:13px}} th{{background:#e8edf3}} th,td{{
padding:8px;border-bottom:1px solid #d8e0e8;text-align:right}}
th:first-child,td:first-child{{text-align:left}}
</style></head><body><main>
<h1>Final portfolio finance statistics</h1>
<p>Generated {html.escape(generated)} from
<code>{html.escape(str(input_path))}</code>.</p>
<div class="note">The table summarizes fixed
<code>{html.escape(model)}</code> portfolios through
{complete_through_year}. The mean excess compares
each annual portfolio return with the monthly SPY investment return for the
same year.</div>
<section><h2>Annual statistics</h2>{_display_table(statistics)}</section>
<section><h2>Annual source values</h2>
{model_yearly.to_html(index=False, border=0, escape=True)}</section>
<div class="note warn"><b>Inference limit:</b> the t statistic, p value, and
confidence interval are unadjusted. Six annual observations provide little
precision. The calculation does not correct for overlapping trades, repeated
model tests, or the retrospective choice of the portfolio rule. It is descriptive
support, not confirmatory evidence.</div>
</main></body></html>"""


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-csv", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--complete-through-year",
        type=int,
        default=DEFAULT_COMPLETE_THROUGH_YEAR,
    )
    args = parser.parse_args(argv)
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise SystemExit(
            f"refusing to overwrite non-empty result directory: {args.output_dir}"
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)

    yearly = pd.read_csv(args.input_csv)
    statistics = calculate_statistics(
        yearly,
        model=args.model,
        complete_through_year=args.complete_through_year,
    )
    statistics.to_csv(
        args.output_dir / "portfolio_finance_statistics.csv", index=False
    )
    (args.output_dir / "portfolio_finance_statistics.html").write_text(
        render_html(
            statistics,
            yearly,
            input_path=args.input_csv,
            model=args.model,
            complete_through_year=args.complete_through_year,
        ),
        encoding="utf-8",
    )
    source_hash = hashlib.sha256(args.input_csv.read_bytes()).hexdigest()
    config = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "input_csv": str(args.input_csv),
        "input_sha256": source_hash,
        "model": args.model,
        "complete_through_year": args.complete_through_year,
        "years": sorted(
            yearly.loc[
                yearly["model"].eq(args.model)
                & yearly["test_year"].le(args.complete_through_year),
                "test_year",
            ]
            .astype(int)
            .unique()
            .tolist()
        ),
        "warning": (
            "annual t statistic, p value, and confidence interval are "
            "unadjusted"
        ),
    }
    (args.output_dir / "run_config.json").write_text(
        json.dumps(config, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "output_dir": str(args.output_dir),
                "rows": len(statistics),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
