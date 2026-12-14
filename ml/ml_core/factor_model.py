"""Calendar time factor regression tools (Fama French and Carhart).

This module answers one question: how much of a strategy's return is explained
by common factor exposures (market, size, value, momentum) and how much is
left over as alpha. It provides:

- a parser for the Kenneth French data library daily CSV files;
- a calendar time portfolio builder that turns complete overlapping 20 session
  event holds into one daily equal weight return series;
- a helper that trims a funded equity path to the period in which the strategy
  is active, including the final sale return;
- ordinary least squares with Newey West (HAC) standard errors, implemented
  with numpy so no new dependency is required.

Conventions:

- Factor values in the French files are percents; this module converts them to
  decimal daily returns. The missing codes -99.99 and -999 become NaN.
- Regressions use risk free excess returns (portfolio return minus RF) on the
  factor returns, the standard Fama French form. The thesis's SPY excess
  framing is related but different, and the caller must label the switch.
- The annualized alpha is the daily alpha multiplied by 252 (arithmetic).
- The Newey West covariance uses Bartlett weights and a T/(T-k) degrees of
  freedom correction; the default lag count follows the Newey West (1994)
  rule of thumb ``floor(4 * (T/100)^(2/9))``.

Nothing here reads the database. All inputs are frames, series, and files.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

FACTOR_MISSING_CODES = (-99.99, -999.0)
_DATE_ROW = re.compile(r"^\s*(\d{8})\s*,")

# Canonical column names used everywhere downstream.
FACTOR_RENAMES = {
    "mkt-rf": "mkt_rf",
    "smb": "smb",
    "hml": "hml",
    "rf": "rf",
    "mom": "mom",
}

REGRESSION_SPECS: dict[str, tuple[str, ...]] = {
    "capm": ("mkt_rf",),
    "ff3": ("mkt_rf", "smb", "hml"),
    "carhart": ("mkt_rf", "smb", "hml", "mom"),
}


def parse_french_daily_csv(
    path: str | Path, expected_columns: tuple[str, ...]
) -> pd.DataFrame:
    """Parse one Kenneth French daily CSV file into decimal returns.

    The files carry a text preamble, a header row, daily rows keyed by an
    eight digit date, and trailing annual blocks keyed by four digit years.
    Only the eight digit daily rows are read, so the annual blocks are
    ignored by construction. ``expected_columns`` names the value columns in
    file order (for example ``("Mkt-RF", "SMB", "HML", "RF")``) and is
    validated against the header row when one is present.
    """
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    data_rows: list[tuple[str, list[str]]] = []
    header_cells: list[str] | None = None
    for line in lines:
        match = _DATE_ROW.match(line)
        if match:
            cells = [cell.strip() for cell in line.split(",")]
            data_rows.append((cells[0], cells[1:]))
        elif not data_rows and "," in line:
            cells = [cell.strip() for cell in line.split(",")]
            if any(re.search(r"[A-Za-z]", cell) for cell in cells[1:]):
                header_cells = [cell for cell in cells[1:] if cell]
    if not data_rows:
        raise ValueError(f"no daily rows found in French factor file: {path}")
    if header_cells is not None:
        normalized_header = [cell.lower() for cell in header_cells]
        normalized_expected = [name.lower() for name in expected_columns]
        if normalized_header[: len(normalized_expected)] != normalized_expected:
            raise ValueError(
                f"unexpected columns in {path}: header {header_cells} does not "
                f"start with expected {list(expected_columns)}"
            )
    n_cols = len(expected_columns)
    dates = []
    values = []
    for date_text, cells in data_rows:
        if len(cells) < n_cols:
            raise ValueError(
                f"daily row in {path} has {len(cells)} value cells, "
                f"expected at least {n_cols}: date {date_text}"
            )
        dates.append(date_text)
        values.append([float(cell) for cell in cells[:n_cols]])
    frame = pd.DataFrame(
        values,
        index=pd.to_datetime(dates, format="%Y%m%d"),
        columns=list(expected_columns),
    )
    for code in FACTOR_MISSING_CODES:
        frame = frame.mask(frame.eq(code))
    frame = frame / 100.0
    frame.index.name = "date"
    if frame.index.has_duplicates:
        raise ValueError(f"duplicate dates in French factor file: {path}")
    return frame.sort_index()


def load_factor_series(
    factors_csv: str | Path, momentum_csv: str | Path
) -> pd.DataFrame:
    """Join the daily three factor file and the daily momentum file.

    Returns a frame with columns ``mkt_rf, smb, hml, rf, mom`` in decimal
    daily returns on the common dates of both files.
    """
    factors = parse_french_daily_csv(
        factors_csv, ("Mkt-RF", "SMB", "HML", "RF")
    )
    momentum = parse_french_daily_csv(momentum_csv, ("Mom",))
    factors.columns = [FACTOR_RENAMES[c.lower()] for c in factors.columns]
    momentum.columns = ["mom"]
    joined = factors.join(momentum, how="inner").dropna()
    if joined.empty:
        raise ValueError(
            "factor and momentum files share no complete daily observations"
        )
    return joined


def build_calendar_time_returns(
    selected: pd.DataFrame,
    price_lookup: dict[tuple[str, object], pd.Series],
    *,
    hold_days: int = 20,
) -> tuple[pd.Series, pd.Series, dict[str, int]]:
    """Equal weight calendar time daily returns of overlapping event holds.

    Each selected row enters at the first close strictly after its
    ``entry_date`` (the next close convention of the funded portfolio) and
    contributes its close to close returns for the following ``hold_days``
    sessions of its own trading calendar. The portfolio return on a date is
    the equal weight mean over all positions active on that date. Dates with
    no active position are absent from the returned series.

    A row is used only when its complete next close holding path is available,
    matching the funded simulator's priceability rule. Returns
    ``(returns, active_positions, stats)`` where ``stats`` counts the picks
    used and those skipped for missing or incomplete prices.
    """
    if hold_days < 1:
        raise ValueError("hold_days must be at least one session")
    required = {"entry_date", "price_key"}
    missing = required - set(selected.columns)
    if missing:
        raise ValueError(f"selected frame lacks required columns: {sorted(missing)}")
    sums: dict[pd.Timestamp, float] = {}
    counts: dict[pd.Timestamp, int] = {}
    used = 0
    skipped_no_prices = 0
    skipped_incomplete_hold = 0
    for row in selected.itertuples(index=False):
        series = price_lookup.get(row.price_key)
        if series is None or series.empty:
            skipped_no_prices += 1
            continue
        future = series[series.index > row.entry_date]
        if len(future) <= hold_days:
            skipped_incomplete_hold += 1
            continue
        closes = future.iloc[: hold_days + 1].astype(float)
        returns = closes.pct_change().dropna()
        if len(returns) != hold_days:
            raise AssertionError("complete hold did not produce the expected returns")
        used += 1
        for date, value in returns.items():
            sums[date] = sums.get(date, 0.0) + float(value)
            counts[date] = counts.get(date, 0) + 1
    if not sums:
        raise ValueError("no calendar time returns produced from the selections")
    dates = sorted(sums)
    mean_returns = pd.Series(
        [sums[d] / counts[d] for d in dates],
        index=pd.DatetimeIndex(dates, name="date"),
        name="portfolio_return",
    )
    active = pd.Series(
        [counts[d] for d in dates],
        index=mean_returns.index,
        name="active_positions",
    )
    stats = {
        "picks_used": used,
        "picks_skipped_no_prices": skipped_no_prices,
        "picks_skipped_incomplete_hold": skipped_incomplete_hold,
        "days": len(mean_returns),
    }
    return mean_returns, active, stats


def funded_returns_during_strategy(equity: pd.DataFrame) -> pd.Series:
    """Return the funded book returns from its first exposure through final sale.

    Portfolio drivers load a calendar buffer so every intended exit has a
    price. The simulator therefore emits flat cash rows after all positions
    have closed. Those buffer rows are data-loading slack, not part of the
    strategy period. This helper starts at the first row with an open position
    and ends on the first row after the final active row, which captures the
    last sale return without retaining the arbitrary trailing cash period.
    """
    required = {"date", "equity", "open_positions"}
    missing = required - set(equity.columns)
    if missing:
        raise ValueError(f"equity frame lacks required columns: {sorted(missing)}")
    frame = equity.copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="raise")
    frame = frame.sort_values("date").reset_index(drop=True)
    active_indices = np.flatnonzero(
        pd.to_numeric(frame["open_positions"], errors="raise").to_numpy() > 0
    )
    if len(active_indices) == 0:
        raise ValueError("funded equity path has no active positions")
    start = int(active_indices[0])
    stop = int(active_indices[-1]) + 2
    if stop > len(frame):
        raise ValueError("funded equity path ends before the final sale is recorded")
    strategy = frame.iloc[start:stop].copy()
    returns = strategy.set_index("date")["equity"].astype(float).pct_change().dropna()
    if returns.empty:
        raise ValueError("funded equity path produced no strategy returns")
    returns.name = "portfolio_return"
    return returns


def default_newey_west_lags(nobs: int) -> int:
    """Newey West (1994) rule of thumb lag count."""
    if nobs < 2:
        raise ValueError("need at least two observations")
    return int(np.floor(4.0 * (nobs / 100.0) ** (2.0 / 9.0)))


def newey_west_ols(
    y: np.ndarray, x: np.ndarray, *, lags: int
) -> dict[str, np.ndarray | float | int]:
    """OLS with Newey West standard errors. ``x`` must include the intercept.

    Uses Bartlett weights ``1 - l/(lags+1)`` and multiplies the sandwich
    covariance by ``T/(T-k)`` as a degrees of freedom correction.
    """
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    if y.ndim != 1 or x.ndim != 2 or len(y) != len(x):
        raise ValueError("y must be a vector and x a matrix with matching rows")
    nobs, k = x.shape
    if nobs <= k:
        raise ValueError("more parameters than observations")
    if lags < 0 or lags >= nobs:
        raise ValueError("lags must satisfy 0 <= lags < observations")
    xtx = x.T @ x
    beta = np.linalg.solve(xtx, x.T @ y)
    residuals = y - x @ beta
    scores = x * residuals[:, None]
    meat = scores.T @ scores
    for lag in range(1, lags + 1):
        weight = 1.0 - lag / (lags + 1.0)
        gamma = scores[lag:].T @ scores[:-lag]
        meat += weight * (gamma + gamma.T)
    bread = np.linalg.inv(xtx)
    cov = bread @ meat @ bread * (nobs / (nobs - k))
    se = np.sqrt(np.diag(cov))
    centered = y - y.mean()
    total_ss = float(centered @ centered)
    resid_ss = float(residuals @ residuals)
    r_squared = 1.0 - resid_ss / total_ss if total_ss > 0 else np.nan
    return {
        "beta": beta,
        "se": se,
        "t": beta / se,
        "r_squared": r_squared,
        "nobs": int(nobs),
        "lags": int(lags),
    }


def run_factor_regressions(
    returns: pd.Series,
    factors: pd.DataFrame,
    *,
    series_label: str,
    window_label: str,
    frequency_label: str = "daily",
    trading_periods_per_year: float = 252.0,
    lags: int | None = None,
) -> pd.DataFrame:
    """Run the CAPM, FF3, and Carhart regressions on one excess return series.

    ``returns`` are plain portfolio returns; the risk free rate from
    ``factors`` is subtracted before regressing. One summary row per
    specification is returned.
    """
    frame = factors.join(returns.rename("portfolio"), how="inner").dropna()
    if len(frame) < 30:
        raise ValueError(
            f"only {len(frame)} overlapping observations for {series_label} "
            f"{window_label}; too few for a factor regression"
        )
    excess = (frame["portfolio"] - frame["rf"]).to_numpy()
    used_lags = default_newey_west_lags(len(frame)) if lags is None else lags
    rows = []
    for spec, factor_cols in REGRESSION_SPECS.items():
        x = np.column_stack(
            [np.ones(len(frame))] + [frame[c].to_numpy() for c in factor_cols]
        )
        fit = newey_west_ols(excess, x, lags=used_lags)
        row: dict[str, object] = {
            "series": series_label,
            "window": window_label,
            "frequency": frequency_label,
            "specification": spec,
            "nobs": fit["nobs"],
            "newey_west_lags": fit["lags"],
            "alpha_per_period": float(fit["beta"][0]),
            "alpha_annualized": float(fit["beta"][0]) * trading_periods_per_year,
            "alpha_t_unadjusted": float(fit["t"][0]),
            "r_squared": fit["r_squared"],
        }
        for position, name in enumerate(factor_cols, start=1):
            row[f"beta_{name}"] = float(fit["beta"][position])
            row[f"t_{name}"] = float(fit["t"][position])
        rows.append(row)
    return pd.DataFrame(rows)


def aggregate_monthly_sums(
    returns: pd.Series, factors: pd.DataFrame
) -> tuple[pd.Series, pd.DataFrame]:
    """Aggregate daily values to monthly arithmetic sums.

    Summing daily simple returns within each month is an approximation of the
    monthly return that keeps the regression linear in the same factors; the
    caller must label results built this way as an approximation.
    """
    frame = factors.join(returns.rename("portfolio"), how="inner").dropna()
    if frame.empty:
        raise ValueError("no overlapping daily observations to aggregate")
    monthly = frame.groupby(pd.Grouper(freq="ME")).sum()
    counts = frame.groupby(pd.Grouper(freq="ME")).size()
    monthly = monthly[counts >= 5]
    return monthly["portfolio"], monthly.drop(columns=["portfolio"])
