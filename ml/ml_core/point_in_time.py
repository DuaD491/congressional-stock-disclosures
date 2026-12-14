"""Point-in-time history features computed over the combined event dataset.

Fixes the 2023/2024 discontinuity documented in
the project's recorded continuity audit. The combined
dataset concatenates historical rows (``ml_baseline_events``, used <= 2023)
with live-pipeline rows (``ml_live_events``, used >= 2024). In the raw live
view the four politician-history features are hard-coded placeholders and
``ticker_prior_trades_1y`` restarts at the boundary because its window only
sees rows inside the live table.

``enrich_combined_history`` recomputes the five history features over the full
chronological combined frame so that:

- live rows see prior HISTORICAL trades, not just live ones;
- nothing uses look-ahead information (a prior trade counts only when its
  filing -- and, for the skill score, its 20-session exit -- precede the
  current filing; the trade-side variant additionally requires the prior
  trade's date to precede the current trade date);
- the neutral score 0.5 and the shrinkage formula are preserved.

The scoring/counting logic is the same proven implementation used by
``ml/build_baseline_events.py``; both that script and this module call the
functions here, so there is a single implementation. The only addition for the
combined path is the politician grouping KEY: historical and live sources use
different name formats ("Roberts, Pat" vs "Hon. Pat Roberts"), so we group on a
normalized identity key (``politician_name_key``) built from the existing
``clean_tokens`` utility instead of the raw name.
"""
import numpy as np
import pandas as pd

from audit_committee_identity_matches import clean_tokens

POLITICIAN_SKILL_SHRINKAGE = 10.0
POLITICIAN_SKILL_NEUTRAL_RATE = 0.5

# The five features this module owns. ``politician_skill_score_*`` take the
# neutral 0.5 when no prior history is known; the counts take 0.
HISTORY_FEATURES = (
    "ticker_prior_trades_1y",
    "politician_prior_known_trades_disclosure",
    "politician_skill_score_disclosure",
    "politician_prior_known_trades_trade",
    "politician_skill_score_trade",
)

_POLITICIAN_DEFAULTS = {
    "politician_prior_known_trades_disclosure": 0,
    "politician_prior_known_count_disclosure": 0,
    "politician_prior_win_rate_disclosure": np.nan,
    "politician_prior_mean_excess_return_disclosure": np.nan,
    "politician_skill_score_disclosure": POLITICIAN_SKILL_NEUTRAL_RATE,
    "politician_prior_known_trades_trade": 0,
    "politician_prior_known_count_trade": 0,
    "politician_prior_win_rate_trade": np.nan,
    "politician_prior_mean_excess_return_trade": np.nan,
    "politician_skill_score_trade": POLITICIAN_SKILL_NEUTRAL_RATE,
}


def politician_name_key(value: object) -> object:
    """Normalized cross-source identity key for a politician name.

    Lowercases, strips titles/suffixes (via ``clean_tokens``), then sorts the
    UNIQUE tokens. This collapses "Roberts, Pat" and "Hon. Pat Roberts" to the
    same key, and -- because tokens are de-duplicated -- also bridges a
    duplicated-token parse such as "Hon. Scott Scott Franklin" to the clean
    "Scott Franklin" identity. For names without repeated tokens this is
    identical to a plain token-sorted key. Returns ``np.nan`` for blank names
    so they are not pooled together.
    """
    tokens = sorted(set(clean_tokens(value)))
    return " ".join(tokens) if tokens else np.nan


def compute_ticker_prior_trades_1y(
    frame: pd.DataFrame,
    *,
    universe: pd.DataFrame | None = None,
) -> pd.Series:
    """Count prior same-ticker disclosures filed in the trailing 365 days.

    For each row in ``frame``, counts disclosures of the same ticker filed in
    ``[filed - 365d, filed)`` (strictly before the current filing) found in
    ``universe``. ``universe`` should be all ML event-table rows
    (``ml_baseline_events`` / ``ml_live_events``) within the source boundaries,
    INCLUDING rows without a completed 20-session label -- whether a prior
    trade later received a label is a data-availability artifact, not
    information known at disclosure time. (It does not include raw disclosures
    that never entered the event tables, e.g. purchases dropped for missing
    prices.) When ``universe`` is ``None`` the frame counts against itself (the
    historical-table behavior in ``build_baseline_events``).

    Returns an int Series aligned to ``frame.index``; date-set based, so
    independent of row order.
    """
    cur_ticker = frame["ticker_normalized"].to_numpy()
    cur_filed = pd.to_datetime(frame["filed_date"], errors="coerce").dt.normalize().to_numpy()

    source = frame if universe is None else universe
    uni = pd.DataFrame(
        {
            "ticker": source["ticker_normalized"].to_numpy(),
            "filed": pd.to_datetime(source["filed_date"], errors="coerce").dt.normalize().to_numpy(),
        }
    ).dropna(subset=["filed"])
    # Sorted filing-date array per ticker, for searchsorted window counts.
    sorted_dates = {ticker: np.sort(group["filed"].to_numpy()) for ticker, group in uni.groupby("ticker", sort=False)}

    window = np.timedelta64(365, "D")
    out = np.zeros(len(frame), dtype=int)
    for i in range(len(frame)):
        filed = cur_filed[i]
        if np.isnat(filed):
            continue
        dates = sorted_dates.get(cur_ticker[i])
        if dates is None:
            continue
        lo = int(np.searchsorted(dates, filed - window, side="left"))
        hi = int(np.searchsorted(dates, filed, side="left"))
        out[i] = hi - lo
    return pd.Series(out, index=frame.index)


def _skill_score(wins: float, count: int) -> float:
    """Shrunk win rate toward the neutral 0.5 with the documented k=10."""
    return (wins + POLITICIAN_SKILL_NEUTRAL_RATE * POLITICIAN_SKILL_SHRINKAGE) / (
        count + POLITICIAN_SKILL_SHRINKAGE
    )


def compute_politician_history(
    frame: pd.DataFrame,
    *,
    name_keys: pd.Series | None = None,
) -> pd.DataFrame:
    """Recompute the politician prior-trade counts and shrunk skill scores.

    ``name_keys`` is the grouping key Series aligned to ``frame.index``; pass
    the raw ``name`` column to reproduce the historical-only behavior, or
    ``frame["name"].map(politician_name_key)`` to bridge sources. Blank keys
    (NaN) are not pooled and keep the neutral defaults.

    A prior trade contributes to the disclosure-side score only if its filing
    AND its 20-session exit precede the current filing; the trade-side variant
    additionally requires its trade date before the current trade date. Only
    labeled prior trades (known 20-session outcome) enter the pool. The neutral
    score is 0.5 and the shrinkage formula is preserved.

    Implementation note: the per-politician inner loop works on NumPy arrays
    (not per-row pandas ``.at`` writes) so the enrichment runs in a few seconds
    on the full combined dataset; results are identical to the reference
    pandas implementation in the project history.
    """
    data = frame.copy()
    n = len(data)
    filed = pd.to_datetime(data["filed_date"], errors="coerce")
    traded = pd.to_datetime(data["traded_date"], errors="coerce")
    exit_ = pd.to_datetime(data["exit_date"], errors="coerce")
    if name_keys is None:
        name_keys = data["name"]
    keys = pd.Series(name_keys, index=data.index).replace("", np.nan)
    label = pd.to_numeric(data["label_excess_20d"], errors="coerce")
    excess = pd.to_numeric(data["excess_return_20d"], errors="coerce")
    labeled = label.notna() & excess.notna() & filed.notna() & exit_.notna()

    f = filed.to_numpy()
    tr = traded.to_numpy()
    ex = exit_.to_numpy()
    lab = label.to_numpy(dtype=float)
    exc = excess.to_numpy(dtype=float)
    is_lab = labeled.to_numpy()
    key_arr = keys.to_numpy(dtype=object)

    cnt_d = np.zeros(n, dtype=int)
    cnt_t = np.zeros(n, dtype=int)
    score_d = np.full(n, POLITICIAN_SKILL_NEUTRAL_RATE)
    score_t = np.full(n, POLITICIAN_SKILL_NEUTRAL_RATE)
    wr_d = np.full(n, np.nan)
    wr_t = np.full(n, np.nan)
    me_d = np.full(n, np.nan)
    me_t = np.full(n, np.nan)

    groups: dict[object, list[int]] = {}
    for i in range(n):
        key = key_arr[i]
        if key is None or (isinstance(key, float) and np.isnan(key)):
            continue  # unidentified politician: keep neutral defaults, no pooling
        groups.setdefault(key, []).append(i)

    for positions in groups.values():
        pos = np.array(positions)
        pool = pos[is_lab[pos]]
        if pool.size == 0:
            continue
        p_filed = f[pool]
        p_exit = ex[pool]
        p_traded = tr[pool]
        p_label = lab[pool]
        p_excess = exc[pool]
        for i in pos:
            current_filed = f[i]
            if np.isnat(current_filed):
                continue
            disc = (p_filed < current_filed) & (p_exit < current_filed)
            count = int(disc.sum())
            cnt_d[i] = count
            if count:
                wins = float(p_label[disc].sum())
                wr_d[i] = wins / count
                me_d[i] = float(p_excess[disc].mean())
                score_d[i] = _skill_score(wins, count)

            current_traded = tr[i]
            if np.isnat(current_traded):
                continue
            trade = disc & (p_traded < current_traded)
            count_t = int(trade.sum())
            cnt_t[i] = count_t
            if count_t:
                wins_t = float(p_label[trade].sum())
                wr_t[i] = wins_t / count_t
                me_t[i] = float(p_excess[trade].mean())
                score_t[i] = _skill_score(wins_t, count_t)

    data["politician_prior_known_trades_disclosure"] = cnt_d
    data["politician_prior_known_count_disclosure"] = cnt_d
    data["politician_prior_win_rate_disclosure"] = wr_d
    data["politician_prior_mean_excess_return_disclosure"] = me_d
    data["politician_skill_score_disclosure"] = score_d
    data["politician_prior_known_trades_trade"] = cnt_t
    data["politician_prior_known_count_trade"] = cnt_t
    data["politician_prior_win_rate_trade"] = wr_t
    data["politician_prior_mean_excess_return_trade"] = me_t
    data["politician_skill_score_trade"] = score_t
    return data


def compute_co_trade_counts(
    frame: pd.DataFrame,
    *,
    universe: pd.DataFrame | None = None,
    name_keys: pd.Series | None = None,
    window_days: int = 5,
) -> pd.Series:
    """Unified public-known co-trade count for every row.

    For each row, counts the DISTINCT OTHER politician identities who traded the
    same ticker within ``+/- window_days`` calendar days of this row's trade and
    whose disclosure was already public -- i.e. filed STRICTLY before this row's
    filing (a same-day filing is not yet public). Identity uses
    ``politician_name_key`` so the same person is not double-counted across the
    historical/live name formats, and never counts as their own co-trader.

    ``universe`` is the pool of disclosures to count against; pass ALL event-table
    rows across BOTH chambers and BOTH source periods (labeled or not) so the
    count is consistent everywhere and does not reset at the House/Senate or
    2023/2024 boundaries. When ``None`` the frame counts against itself.

    Returns an int Series aligned to ``frame.index``; date-set based, so
    independent of row order.
    """
    if name_keys is None:
        name_keys = frame["name"].map(politician_name_key)
    cur_key = pd.Series(name_keys, index=frame.index).to_numpy(dtype=object)
    cur_ticker = frame["ticker_normalized"].to_numpy()
    cur_traded = pd.to_datetime(frame["traded_date"], errors="coerce").dt.normalize().to_numpy()
    cur_filed = pd.to_datetime(frame["filed_date"], errors="coerce").dt.normalize().to_numpy()

    src = frame if universe is None else universe
    u_ticker = src["ticker_normalized"].to_numpy()
    u_traded = pd.to_datetime(src["traded_date"], errors="coerce").dt.normalize().to_numpy()
    u_filed = pd.to_datetime(src["filed_date"], errors="coerce").dt.normalize().to_numpy()
    u_key = src["name"].map(politician_name_key).to_numpy(dtype=object)

    by_ticker: dict[object, list[int]] = {}
    for i in range(len(src)):
        by_ticker.setdefault(u_ticker[i], []).append(i)
    grouped = {
        t: (u_traded[ix], u_filed[ix], u_key[ix])
        for t, members in by_ticker.items()
        for ix in [np.array(members)]
    }

    window = np.timedelta64(window_days, "D")
    out = np.zeros(len(frame), dtype=int)
    for i in range(len(frame)):
        key = cur_key[i]
        traded = cur_traded[i]
        filed = cur_filed[i]
        if np.isnat(traded) or np.isnat(filed) or key is None or (isinstance(key, float) and pd.isna(key)):
            continue
        group = grouped.get(cur_ticker[i])
        if group is None:
            continue
        g_traded, g_filed, g_key = group
        mask = (g_traded >= traded - window) & (g_traded <= traded + window) & (g_filed < filed) & (g_key != key)
        if not mask.any():
            continue
        others = {
            k for k in g_key[mask].tolist()
            if k is not None and not (isinstance(k, float) and pd.isna(k))
        }
        out[i] = len(others)
    return pd.Series(out, index=frame.index)


def enrich_combined_history(
    frame: pd.DataFrame,
    *,
    ticker_universe: pd.DataFrame | None = None,
    cotrade_universe: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Recompute the five history features over a combined historical+live frame.

    Overwrites ``ticker_prior_trades_1y`` and the four politician-history
    features with point-in-time values that span the 2023/2024 source
    boundary. Politicians are matched across sources with
    ``politician_name_key``.

    ``ticker_universe`` is the set of ML event-table rows used to count prior
    ticker trades; pass all historical+live event rows (labeled or not) so the
    count is not restricted to rows that happen to carry a completed 20-session
    label. The politician skill pool stays label-filtered (a skill score needs
    a known outcome). When ``ticker_universe`` is ``None`` the ticker count
    falls back to ``frame`` itself. Returns a new frame; the input is not
    mutated.
    """
    data = frame.copy()
    data["ticker_prior_trades_1y"] = compute_ticker_prior_trades_1y(data, universe=ticker_universe)
    name_keys = data["name"].map(politician_name_key)
    data = compute_politician_history(data, name_keys=name_keys)
    # Unify co-trade across chambers and source periods (overwrites the per-source,
    # per-chamber value each builder stored) so the feature is consistent for the
    # combined model frame.
    data["co_trade_count_5d_public_known"] = compute_co_trade_counts(
        data, universe=cotrade_universe, name_keys=name_keys
    )
    return data
