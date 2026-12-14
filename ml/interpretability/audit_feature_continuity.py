"""Audit the historical/live feature discontinuity at the 2023/2024 boundary.

The combined ML dataset uses historical rows (``ml_baseline_events_spycandidate``, the
third-party Quiver-derived dump) through 2023 and live-pipeline rows
(``ml_live_events_spyclean``, built by ``congress_ptr/trade_price_events.py``) from 2024
onward. Several politician-history features are hard-coded placeholders in the
live view, and ``ticker_prior_trades_1y`` restarts counting at the 2024
boundary because its window only sees rows inside the live table.

This script compares the stored source columns with the point-in-time enriched
model frame and writes per-source, per-year statistics.

Quick run (seconds, read-only):

    .venv/bin/python ml/interpretability/audit_feature_continuity.py
"""
import argparse
import html
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ML_DIR = Path(__file__).resolve().parents[1]
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from ml_core.point_in_time import politician_name_key  # noqa: E402


# Features under audit. The first is a real computed feature that *restarts*
# in the live table; the other four are hard-coded placeholders in the live
# view. NEUTRAL_VALUES marks the "no information" sentinel each feature takes.
AUDIT_FEATURES = [
    "ticker_prior_trades_1y",
    "politician_prior_known_trades_disclosure",
    "politician_skill_score_disclosure",
    "politician_prior_known_trades_trade",
    "politician_skill_score_trade",
]
NEUTRAL_VALUES = {
    "ticker_prior_trades_1y": 0.0,
    "politician_prior_known_trades_disclosure": 0.0,
    "politician_skill_score_disclosure": 0.5,
    "politician_prior_known_trades_trade": 0.0,
    "politician_skill_score_trade": 0.5,
}

# Which table feeds the combined dataset in each year, mirroring
# ml_core.datasets.load_combined_events (historical <= 2023, live >= 2024).
HISTORICAL_END_YEAR = 2023
LIVE_START_YEAR = 2024


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Audit historical/live feature continuity at the 2023/2024 boundary."
    )
    parser.add_argument("--db-path", default="data/ptr.db")
    parser.add_argument("--historical-table", default="ml_baseline_events_spycandidate")
    parser.add_argument("--live-table", default="ml_live_events_spyclean")
    parser.add_argument(
        "--csv-output",
        default="generated_results/continuity/ml_feature_continuity_audit.csv",
    )
    parser.add_argument(
        "--html-output",
        default="generated_results/continuity/ml_feature_continuity_audit.html",
    )
    parser.add_argument(
        "--no-enriched",
        action="store_true",
        help="Skip the after-fix enriched comparison (raw-tables-only, fastest).",
    )
    return parser


def load_features(conn: sqlite3.Connection, table: str, source: str) -> pd.DataFrame:
    cols = ", ".join(["filed_date", *AUDIT_FEATURES])
    frame = pd.read_sql_query(f"SELECT {cols} FROM {table}", conn)
    frame["source"] = source
    frame["filed_date"] = pd.to_datetime(frame["filed_date"], errors="coerce")
    frame["year"] = frame["filed_date"].dt.year
    frame = frame.dropna(subset=["year"]).copy()
    frame["year"] = frame["year"].astype(int)
    return frame


def describe_group(values: pd.Series, feature: str) -> dict[str, object]:
    numeric = pd.to_numeric(values, errors="coerce")
    n = int(len(numeric))
    non_null = numeric.dropna()
    n_non_null = int(len(non_null))
    neutral = NEUTRAL_VALUES[feature]
    return {
        "feature": feature,
        "rows": n,
        "missing_rate": float((n - n_non_null) / n) if n else float("nan"),
        "mean": float(non_null.mean()) if n_non_null else float("nan"),
        "median": float(non_null.median()) if n_non_null else float("nan"),
        "std": float(non_null.std(ddof=1)) if n_non_null > 1 else 0.0,
        "min": float(non_null.min()) if n_non_null else float("nan"),
        "max": float(non_null.max()) if n_non_null else float("nan"),
        "zero_rate": float((non_null == 0.0).mean()) if n_non_null else float("nan"),
        "neutral_half_rate": float((non_null == 0.5).mean()) if n_non_null else float("nan"),
        "neutral_value": neutral,
        "neutral_rate": float((non_null == neutral).mean()) if n_non_null else float("nan"),
        "n_unique": int(non_null.nunique()),
        "is_constant": bool(n_non_null > 0 and non_null.nunique() == 1),
    }


def build_audit(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (source, year), group in frame.groupby(["source", "year"], sort=True):
        for feature in AUDIT_FEATURES:
            rows.append({"source": source, "year": int(year), **describe_group(group[feature], feature)})
    audit = pd.DataFrame(rows)
    return audit.sort_values(["feature", "year", "source"]).reset_index(drop=True)


def _distinct_names(conn: sqlite3.Connection, table: str, cutoff: str, *, before: bool) -> list[str]:
    frame = pd.read_sql_query(f"SELECT DISTINCT name, filed_date FROM {table}", conn)
    frame["filed_date"] = pd.to_datetime(frame["filed_date"], errors="coerce")
    cut = pd.Timestamp(cutoff)
    mask = frame["filed_date"] <= cut if before else frame["filed_date"] >= cut
    names = frame.loc[mask & frame["name"].notna(), "name"].astype(str)
    return sorted({n for n in names if n.strip()})


def _names_by_key(names: list[str]) -> dict[str, list[str]]:
    """Group raw name strings by their normalized ``politician_name_key``.

    Blank keys (NaN) are dropped. This collapses spelling/format variants of
    the same person ("Hon. Laurel Lee" / "Hon. Laurel Mrs Lee") to one
    identity, so the audit counts identities, not raw strings.
    """
    out: dict[str, list[str]] = {}
    for name in names:
        key = politician_name_key(name)
        if isinstance(key, float) and np.isnan(key):
            continue
        out.setdefault(key, []).append(name)
    return out


def audit_politician_identities(args: argparse.Namespace) -> pd.DataFrame:
    """Classify each live politician IDENTITY (normalized key) vs the historical roster.

    Live identities (filed >= LIVE_START) are matched to historical identities
    (filed <= HISTORICAL_END) using the SAME key the fix uses
    (``politician_name_key``). The audit operates at key level, so the counts
    are identity counts, not raw name-string counts. Unmatched live identities
    are NOT assumed to be new politicians:

    - ``likely_normalization_mismatch`` -- a historical identity shares >= 2
      name tokens (e.g. both given name and surname) with high token overlap,
      so it is probably the same person under a different normalization and
      would be connected by a name alias. A single shared common name (e.g. a
      shared surname "Moore" or first name "John") is deliberately NOT enough.
    - ``likely_new_unverified`` -- no historical identity shares >= 2 tokens;
      these fall back to the neutral skill score. This is not a claim that they
      are new politicians, only that no historical match was found here.
    """
    conn = sqlite3.connect(args.db_path)
    hist_names = _distinct_names(conn, args.historical_table, f"{HISTORICAL_END_YEAR}-12-31", before=True)
    live_names = _distinct_names(conn, args.live_table, f"{LIVE_START_YEAR}-01-01", before=False)
    conn.close()

    hist_by_key = _names_by_key(hist_names)
    hist_keys = set(hist_by_key)
    # A key is its sorted unique tokens joined by spaces, so the token set is
    # exactly key.split(); a representative raw name is kept for reporting.
    hist_key_tokens = {key: set(key.split()) for key in hist_keys}
    hist_key_repr = {key: sorted(names, key=len)[0] for key, names in hist_by_key.items()}

    live_by_key = _names_by_key(live_names)

    rows = []
    for key, names in sorted(live_by_key.items()):
        matched = key in hist_keys
        tokens = set(key.split())
        best_key, shared, jaccard = "", 0, 0.0
        if not matched:
            for hist_key, hist_tokens in hist_key_tokens.items():
                s = len(tokens & hist_tokens)
                union = len(tokens | hist_tokens)
                j = s / union if union else 0.0
                if (s, j) > (shared, jaccard):
                    shared, jaccard, best_key = s, j, hist_key

        if matched:
            status = "matched"
        elif shared >= 2 and jaccard >= 0.5:
            status = "likely_normalization_mismatch"
        else:
            status = "likely_new_unverified"

        rows.append(
            {
                "live_key": key,
                "live_names": " | ".join(sorted(names)),
                "status": status,
                "best_historical_candidate": hist_key_repr.get(best_key, "") if not matched else "",
                "shared_tokens": shared if not matched else "",
                "token_jaccard": round(jaccard, 3) if not matched else "",
            }
        )
    return pd.DataFrame(rows).sort_values(["status", "live_key"]).reset_index(drop=True)


def load_enriched_features(args: argparse.Namespace) -> pd.DataFrame:
    """Per-row features from the FIXED path (``load_combined_events``), which
    recomputes the five history features point-in-time over the combined frame.
    Returns a frame tagged with ``source`` = ``historical_enriched`` /
    ``live_enriched`` so it audits side by side with the raw tables."""
    from ml_core.datasets import load_combined_events

    combined = load_combined_events(args)
    combined = combined.copy()
    combined["year"] = pd.to_datetime(combined["filed_date"], errors="coerce").dt.year
    combined = combined.dropna(subset=["year"]).copy()
    combined["year"] = combined["year"].astype(int)
    combined["source"] = combined["row_source"].map(
        {"historical": "historical_enriched", "live_pipeline": "live_enriched"}
    )
    keep = ["filed_date", "year", "source", *AUDIT_FEATURES]
    return combined[keep]


def build_fix_comparison(raw_audit: pd.DataFrame, enriched_audit: pd.DataFrame) -> pd.DataFrame:
    """Before/after at the first live year: raw live vs enriched live."""
    raw_live = raw_audit[(raw_audit["source"] == "live") & (raw_audit["year"] == LIVE_START_YEAR)].set_index("feature")
    enr_live = enriched_audit[
        (enriched_audit["source"] == "live_enriched") & (enriched_audit["year"] == LIVE_START_YEAR)
    ].set_index("feature")
    rows = []
    for feature in AUDIT_FEATURES:
        raw = raw_live.loc[feature] if feature in raw_live.index else None
        enr = enr_live.loc[feature] if feature in enr_live.index else None
        raw_const = bool(raw["is_constant"]) if raw is not None else False
        enr_const = bool(enr["is_constant"]) if enr is not None else False
        if raw_const and not enr_const:
            status = "FIXED"
        elif enr_const:
            status = "still constant"
        else:
            status = "changed"
        rows.append(
            {
                "feature": feature,
                "raw_mean": raw["mean"] if raw is not None else float("nan"),
                "raw_unique": int(raw["n_unique"]) if raw is not None else 0,
                "raw_constant": raw_const,
                "raw_neutral_rate": raw["neutral_rate"] if raw is not None else float("nan"),
                "enriched_mean": enr["mean"] if enr is not None else float("nan"),
                "enriched_unique": int(enr["n_unique"]) if enr is not None else 0,
                "enriched_constant": enr_const,
                "enriched_neutral_rate": enr["neutral_rate"] if enr is not None else float("nan"),
                "status": status,
            }
        )
    return pd.DataFrame(rows)


def boundary_comparison(audit: pd.DataFrame) -> pd.DataFrame:
    """Compare historical 2023 against live 2024 for each feature."""
    hist = audit[(audit["source"] == "historical") & (audit["year"] == HISTORICAL_END_YEAR)]
    live = audit[(audit["source"] == "live") & (audit["year"] == LIVE_START_YEAR)]
    hist = hist.set_index("feature")
    live = live.set_index("feature")

    rows = []
    for feature in AUDIT_FEATURES:
        h = hist.loc[feature] if feature in hist.index else None
        live_row = live.loc[feature] if feature in live.index else None
        flags = []
        if live_row is not None and bool(live_row["is_constant"]):
            flags.append("live constant")
        if (
            live_row is not None
            and h is not None
            and not bool(h["is_constant"])
            and bool(live_row["is_constant"])
        ):
            flags.append("collapsed to placeholder")
        if (
            live_row is not None
            and not np.isnan(live_row["neutral_rate"])
            and live_row["neutral_rate"] >= 0.99
        ):
            flags.append(f"~all neutral ({live_row['neutral_value']:g})")
        if h is not None and live_row is not None:
            h_mean, l_mean = h["mean"], live_row["mean"]
            if not (np.isnan(h_mean) or np.isnan(l_mean)) and abs(h_mean) > 1e-9:
                drop = (l_mean - h_mean) / abs(h_mean)
                if abs(drop) >= 0.5:
                    flags.append(f"mean shift {drop * 100:+.0f}%")
        rows.append(
            {
                "feature": feature,
                "hist_2023_mean": h["mean"] if h is not None else float("nan"),
                "hist_2023_unique": int(h["n_unique"]) if h is not None else 0,
                "hist_2023_constant": bool(h["is_constant"]) if h is not None else False,
                "live_2024_mean": live_row["mean"] if live_row is not None else float("nan"),
                "live_2024_unique": int(live_row["n_unique"]) if live_row is not None else 0,
                "live_2024_constant": bool(live_row["is_constant"]) if live_row is not None else False,
                "live_2024_neutral_rate": live_row["neutral_rate"] if live_row is not None else float("nan"),
                "severity": "CRITICAL" if "collapsed to placeholder" in flags else ("WARN" if flags else "ok"),
                "flags": "; ".join(flags) if flags else "",
            }
        )
    return pd.DataFrame(rows)


def detect_default_feature_issues(
    audit: pd.DataFrame,
    *,
    eval_years: tuple[int, ...],
    source: str = "live",
    min_rows: int = 50,
    early_history: frozenset[tuple[str, str, int]] = frozenset(),
) -> list[dict[str, object]]:
    """Detect placeholder-only / unexpectedly constant default features.

    A feature/year is flagged when, in an evaluation year with at least
    ``min_rows`` rows from ``source``, the feature is constant
    (``n_unique == 1``). Legitimate cold-start cases listed in
    ``early_history`` as ``(feature, source, year)`` are exempt, so a genuinely
    empty prior-history window in the first year of a source is not flagged.

    Returns one dict per flagged feature/year with the constant value and
    whether it equals the feature's neutral placeholder.
    """
    issues: list[dict[str, object]] = []
    subset = audit[(audit["source"] == source) & (audit["year"].isin(eval_years))]
    for row in subset.itertuples(index=False):
        if (row.feature, source, int(row.year)) in early_history:
            continue
        if row.rows < min_rows:
            continue
        if not bool(row.is_constant):
            continue
        neutral = NEUTRAL_VALUES.get(row.feature)
        is_placeholder = neutral is not None and abs(float(row.mean) - float(neutral)) < 1e-12
        issues.append(
            {
                "feature": row.feature,
                "source": source,
                "year": int(row.year),
                "rows": int(row.rows),
                "constant_value": float(row.mean),
                "is_placeholder": bool(is_placeholder),
            }
        )
    return issues


def _fmt(value: object, *, pct: bool = False, digits: int = 3) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    if isinstance(value, bool):
        return "yes" if value else "no"
    if pct:
        return f"{float(value) * 100:.1f}%"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return html.escape(str(value))


def write_html(
    audit: pd.DataFrame,
    comparison: pd.DataFrame,
    path: Path,
    fix_comparison: pd.DataFrame | None = None,
    enriched_audit: pd.DataFrame | None = None,
    identity_audit: pd.DataFrame | None = None,
) -> None:
    comp_rows = []
    for row in comparison.itertuples(index=False):
        cls = {"CRITICAL": "crit", "WARN": "warn", "ok": "ok"}[row.severity]
        comp_rows.append(
            f'<tr class="{cls}">'
            f"<td>{html.escape(row.feature)}</td>"
            f"<td class='num'>{_fmt(row.hist_2023_mean)}</td>"
            f"<td class='num'>{row.hist_2023_unique}</td>"
            f"<td class='num'>{_fmt(row.hist_2023_constant)}</td>"
            f"<td class='num'>{_fmt(row.live_2024_mean)}</td>"
            f"<td class='num'>{row.live_2024_unique}</td>"
            f"<td class='num'>{_fmt(row.live_2024_constant)}</td>"
            f"<td class='num'>{_fmt(row.live_2024_neutral_rate, pct=True)}</td>"
            f"<td class='sev'>{html.escape(row.severity)}</td>"
            f"<td>{html.escape(row.flags)}</td>"
            "</tr>"
        )

    feature_blocks = []
    for feature in AUDIT_FEATURES:
        sub = audit[audit["feature"] == feature]
        body = []
        for row in sub.itertuples(index=False):
            boundary = "boundary" if (
                (row.source == "historical" and row.year == HISTORICAL_END_YEAR)
                or (row.source == "live" and row.year == LIVE_START_YEAR)
            ) else ""
            body.append(
                f'<tr class="{boundary}">'
                f"<td>{html.escape(row.source)}</td>"
                f"<td class='num'>{row.year}</td>"
                f"<td class='num'>{row.rows}</td>"
                f"<td class='num'>{_fmt(row.missing_rate, pct=True)}</td>"
                f"<td class='num'>{_fmt(row.mean)}</td>"
                f"<td class='num'>{_fmt(row.median)}</td>"
                f"<td class='num'>{_fmt(row.std)}</td>"
                f"<td class='num'>{_fmt(row.min)}</td>"
                f"<td class='num'>{_fmt(row.max)}</td>"
                f"<td class='num'>{_fmt(row.zero_rate, pct=True)}</td>"
                f"<td class='num'>{_fmt(row.neutral_half_rate, pct=True)}</td>"
                f"<td class='num'>{row.n_unique}</td>"
                f"<td class='num'>{_fmt(row.is_constant)}</td>"
                "</tr>"
            )
        feature_blocks.append(
            f"<h3>{html.escape(feature)} <span class='neutral'>(neutral = {NEUTRAL_VALUES[feature]:g})</span></h3>"
            "<table><thead><tr>"
            "<th>Source</th><th>Year</th><th>Rows</th><th>Missing</th><th>Mean</th>"
            "<th>Median</th><th>Std</th><th>Min</th><th>Max</th><th>Zero rate</th>"
            "<th>0.5 rate</th><th>Unique</th><th>Constant</th>"
            "</tr></thead><tbody>" + "".join(body) + "</tbody></table>"
        )

    fix_section = ""
    if fix_comparison is not None:
        fix_rows = []
        for row in fix_comparison.itertuples(index=False):
            cls = {"FIXED": "ok", "still constant": "crit", "changed": "warn"}.get(row.status, "")
            fix_rows.append(
                f'<tr class="{cls}">'
                f"<td>{html.escape(row.feature)}</td>"
                f"<td class='num'>{_fmt(row.raw_mean)}</td>"
                f"<td class='num'>{row.raw_unique}</td>"
                f"<td class='num'>{_fmt(row.raw_constant)}</td>"
                f"<td class='num'>{_fmt(row.raw_neutral_rate, pct=True)}</td>"
                f"<td class='num'>{_fmt(row.enriched_mean)}</td>"
                f"<td class='num'>{row.enriched_unique}</td>"
                f"<td class='num'>{_fmt(row.enriched_constant)}</td>"
                f"<td class='num'>{_fmt(row.enriched_neutral_rate, pct=True)}</td>"
                f"<td class='sev'>{html.escape(row.status)}</td>"
                "</tr>"
            )
        enriched_blocks = ""
        if enriched_audit is not None:
            blocks = []
            for feature in AUDIT_FEATURES:
                sub = enriched_audit[
                    (enriched_audit["feature"] == feature)
                    & (enriched_audit["source"] == "live_enriched")
                ]
                body = []
                for row in sub.itertuples(index=False):
                    body.append(
                        f"<tr><td class='num'>{row.year}</td><td class='num'>{row.rows}</td>"
                        f"<td class='num'>{_fmt(row.mean)}</td><td class='num'>{_fmt(row.std)}</td>"
                        f"<td class='num'>{_fmt(row.zero_rate, pct=True)}</td>"
                        f"<td class='num'>{_fmt(row.neutral_rate, pct=True)}</td>"
                        f"<td class='num'>{row.n_unique}</td><td class='num'>{_fmt(row.is_constant)}</td></tr>"
                    )
                blocks.append(
                    f"<h3>{html.escape(feature)} (enriched live)</h3>"
                    "<table><thead><tr><th>Year</th><th>Rows</th><th>Mean</th><th>Std</th>"
                    "<th>Zero rate</th><th>Neutral rate</th><th>Unique</th><th>Constant</th>"
                    "</tr></thead><tbody>" + "".join(body) + "</tbody></table>"
                )
            enriched_blocks = "<h3>Enriched live, per year</h3>" + "".join(blocks)
        fix_section = (
            f"<h2>After fix: raw live {LIVE_START_YEAR} vs enriched live {LIVE_START_YEAR}</h2>"
            "<div class='note ok-note'>The enriched columns come from the fixed path "
            "(<code>ml_core.datasets.load_combined_events</code> -> "
            "<code>enrich_combined_history</code>), which recomputes the five features "
            "point-in-time over the combined frame. FIXED = a feature that was a constant "
            "placeholder now varies.</div>"
            "<table><thead><tr>"
            f"<th>Feature</th><th>Raw live {LIVE_START_YEAR} mean</th><th>Raw unique</th>"
            "<th>Raw constant</th><th>Raw neutral rate</th>"
            f"<th>Enriched live {LIVE_START_YEAR} mean</th><th>Enriched unique</th>"
            "<th>Enriched constant</th><th>Enriched neutral rate</th><th>Status</th>"
            f"</tr></thead><tbody>{''.join(fix_rows)}</tbody></table>"
            f"{enriched_blocks}"
        )

    identity_section = ""
    if identity_audit is not None and not identity_audit.empty:
        counts = identity_audit["status"].value_counts().to_dict()
        n_total = int(len(identity_audit))
        n_matched = int(counts.get("matched", 0))
        n_mismatch = int(counts.get("likely_normalization_mismatch", 0))
        n_new = int(counts.get("likely_new_unverified", 0))
        mismatch_rows = []
        for row in identity_audit[identity_audit["status"] == "likely_normalization_mismatch"].itertuples(index=False):
            mismatch_rows.append(
                "<tr class='warn'>"
                f"<td>{html.escape(str(row.live_names))}</td>"
                f"<td>{html.escape(str(row.best_historical_candidate))}</td>"
                f"<td class='num'>{html.escape(str(row.shared_tokens))}</td>"
                f"<td class='num'>{html.escape(str(row.token_jaccard))}</td>"
                "</tr>"
            )
        identity_section = (
            f"<h2>Live politician identity matching</h2>"
            f"<div class='note'>Counted at normalized identity-key level (not raw name strings). "
            f"Of {n_total} distinct live politician identities (filed >= {LIVE_START_YEAR}), "
            f"<b>{n_matched}</b> match a historical identity (the fix connects their history), "
            f"<b>{n_mismatch}</b> are likely normalization mismatches (a historical identity shares both "
            f"given name and surname but the key differs — they would need a name alias to connect), "
            f"and <b>{n_new}</b> have no historical identity sharing >= 2 tokens, so they fall back to the "
            f"neutral skill score (not a claim that they are new politicians). A single shared common "
            f"name is not treated as a match.</div>"
            "<h3>Likely normalization mismatches (actionable)</h3>"
            "<table><thead><tr><th>Live name(s)</th><th>Closest historical name</th>"
            "<th>Shared tokens</th><th>Token Jaccard</th></tr></thead>"
            f"<tbody>{''.join(mismatch_rows) or '<tr><td colspan=4>none</td></tr>'}</tbody></table>"
        )

    document = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Historical/Live Feature Continuity Audit</title>
<style>
:root{{--bg:#f5f6f8;--paper:#fff;--ink:#17212b;--muted:#5c6f82;--line:#d8dee6;--head:#e9edf2;
--crit:#f8e0db;--crit-ink:#9a2b1d;--warn:#fdf3df;--warn-ink:#8a6516;--ok-ink:#176b55;--boundary:#eef5ff}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--ink);font-family:Aptos,"Segoe UI",Arial,sans-serif;line-height:1.45}}
main{{max-width:1280px;margin:0 auto;padding:32px 24px 56px}}h1{{margin:0 0 8px;font-size:30px}}
h2{{font-size:20px;margin:30px 0 8px}}h3{{font-size:16px;margin:22px 0 6px}}
p{{color:var(--muted);max-width:980px}}.neutral{{color:var(--muted);font-weight:400;font-size:13px}}
.note{{background:var(--paper);border:1px solid var(--line);border-left:4px solid var(--crit-ink);border-radius:8px;padding:12px 14px;margin:16px 0}}
.ok-note{{border-left-color:var(--ok-ink)}}
table{{width:100%;border-collapse:collapse;background:var(--paper);border:1px solid var(--line);border-radius:8px;overflow:hidden;font-size:13px;margin-bottom:8px}}
th,td{{padding:7px 9px;border-bottom:1px solid var(--line);text-align:left;white-space:nowrap}}
th{{background:var(--head);font-weight:800}}.num{{text-align:right;font-variant-numeric:tabular-nums}}
tr.boundary td{{background:var(--boundary)}}
tr.crit td{{background:var(--crit)}}tr.crit .sev{{color:var(--crit-ink);font-weight:800}}
tr.warn td{{background:var(--warn)}}tr.warn .sev{{color:var(--warn-ink);font-weight:800}}
tr.ok .sev{{color:var(--ok-ink);font-weight:700}}
</style></head><body><main>
<h1>Historical/Live Feature Continuity Audit</h1>
<p>The combined ML dataset uses the requested historical table through {HISTORICAL_END_YEAR}
and the requested live table from {LIVE_START_YEAR} onward. This report quantifies
the feature discontinuity at that boundary. It is a before-fix baseline; no feature values were changed.</p>
<div class="note"><strong>Read the boundary comparison first.</strong> It contrasts historical {HISTORICAL_END_YEAR}
(the last training-era year for these features) with live {LIVE_START_YEAR} (the first evaluation year that
draws from the live view). CRITICAL = a feature that varied historically collapses to a single placeholder value.</div>
<h2>Boundary comparison: historical {HISTORICAL_END_YEAR} vs live {LIVE_START_YEAR}</h2>
<table><thead><tr>
<th>Feature</th><th>Hist {HISTORICAL_END_YEAR} mean</th><th>Hist unique</th><th>Hist constant</th>
<th>Live {LIVE_START_YEAR} mean</th><th>Live unique</th><th>Live constant</th><th>Live neutral rate</th>
<th>Severity</th><th>Flags</th>
</tr></thead><tbody>{''.join(comp_rows)}</tbody></table>
{fix_section}
{identity_section}
<h2>Per-source, per-year statistics (raw tables, before fix)</h2>
<p>Highlighted rows are the {HISTORICAL_END_YEAR}/{LIVE_START_YEAR} boundary years.</p>
{''.join(feature_blocks)}
</main></body></html>"""
    path.write_text(document, encoding="utf-8")


def main() -> None:
    args = build_parser().parse_args()
    conn = sqlite3.connect(args.db_path)
    historical = load_features(conn, args.historical_table, "historical")
    live = load_features(conn, args.live_table, "live")
    conn.close()

    frame = pd.concat([historical, live], ignore_index=True, sort=False)
    audit = build_audit(frame)
    comparison = boundary_comparison(audit)

    enriched_audit = None
    fix_comparison = None
    csv_audit = audit
    if not args.no_enriched:
        enriched = load_enriched_features(args)
        enriched_audit = build_audit(enriched)
        fix_comparison = build_fix_comparison(audit, enriched_audit)
        csv_audit = pd.concat([audit, enriched_audit], ignore_index=True, sort=False)

    identity_audit = audit_politician_identities(args)

    csv_path = Path(args.csv_output)
    html_path = Path(args.html_output)
    identity_csv_path = csv_path.with_name("ml_politician_identity_match_audit.csv")
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    html_path.parent.mkdir(parents=True, exist_ok=True)
    csv_audit.to_csv(csv_path, index=False)
    identity_audit.to_csv(identity_csv_path, index=False)
    write_html(
        audit,
        comparison,
        html_path,
        fix_comparison=fix_comparison,
        enriched_audit=enriched_audit,
        identity_audit=identity_audit,
    )

    critical = comparison[comparison["severity"] == "CRITICAL"]["feature"].tolist()
    warn = comparison[comparison["severity"] == "WARN"]["feature"].tolist()
    print("Feature continuity audit")
    print(f"  csv : {csv_path}")
    print(f"  html: {html_path}")
    print("Before fix (raw tables):")
    print(f"  CRITICAL (historical signal -> live placeholder): {critical}")
    print(f"  WARN (distribution shift / restart): {warn}")
    if fix_comparison is not None:
        fixed = fix_comparison[fix_comparison["status"] == "FIXED"]["feature"].tolist()
        still = fix_comparison[fix_comparison["status"] == "still constant"]["feature"].tolist()
        print("After fix (enriched combined):")
        print(f"  FIXED (now varies in live {LIVE_START_YEAR}): {fixed}")
        if still:
            print(f"  STILL CONSTANT: {still}")
    counts = identity_audit["status"].value_counts().to_dict()
    print("Politician identity matching (live vs historical):")
    print(f"  csv: {identity_csv_path}")
    print(f"  matched={counts.get('matched', 0)} "
          f"likely_normalization_mismatch={counts.get('likely_normalization_mismatch', 0)} "
          f"likely_new_unverified={counts.get('likely_new_unverified', 0)}")


if __name__ == "__main__":
    main()
