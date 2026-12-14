"""Canonical data-table registry for the submitted thesis package.

Prose rules are guardrails, not enforcement; this module is the enforcement
hook. Analysis drivers import their table defaults from here and record
``run_stamp()`` in their output, so "which data was used" is always explicit
and machine-checkable.

The package contains the frozen SQLite snapshot used for the final thesis
evidence generated on 7 and 8 August 2026. The same-close modeling frame has
17,491 labeled events. The documented 2,049 historical rows without usable
local price histories remain excluded, so the survivorship limitation still
applies. Earlier tables remain in the database only for auditability.
"""
import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

DB_PATH = "data/ptr.db"

# --- CANONICAL frozen inputs (user-approved 2026-07-23) ---------------------
# SPY backfilled to 2014-01-01, orphan normalized trades excluded, fail-closed
# builders (no price substitution, exact benchmark-calendar sessions), and the
# unified cross-chamber / cross-source co_trade definition. Both extended
# integrity audits report ZERO errors.
CANONICAL_SAME_CLOSE_TABLES = {
    "historical": "ml_baseline_events_spycandidate",
    "live": "ml_live_events_spyclean",
}
CANONICAL_NEXT_CLOSE_TABLES = {
    "historical": "ml_baseline_events_spycandidate_nextclose",
    "live": "ml_live_events_spyclean_nextclose",
}

# Official Cboe history staged by ``ml/vix_cboe_variant.py``. The previous
# local series remains in ``market_vix_daily`` as a preserved comparison
# control; new analyses must use this explicit canonical source.
CANONICAL_VIX_TABLE = "market_vix_daily_cboe"
SUPERSEDED_VIX_TABLE = "market_vix_daily"
CANONICAL_VIX_PROVENANCE = {
    "promoted_utc": "2026-07-24",
    "source": "official Cboe VIX_History.csv",
    "rows": 4117,
    "source_file": "data/external/VIX_History.csv",
    "frozen_table": CANONICAL_VIX_TABLE,
}

# Verified feature semantics adopted after the 2026-07-24 source audit:
# preserve exact historical dollar amounts and distinguish missing sector
# metadata from a known committee-sector no-match. The prior behavior remains
# available as the explicit ``control`` sensitivity variant.
CANONICAL_ACTIVE_FEATURE_VARIANT = "exact_trade_size_sector_unknown"

# Verified clean combined LABELED count for the canonical same-close inputs
# (was 17,526 on the superseded *_samefresh tables).
VERIFIED_CLEAN_COMBINED_ROWS = 17491

# Frozen provenance of the database included with this submission package.
FROZEN_PROVENANCE = {
    "frozen_utc": "2026-08-08",
    "db_sha256": "84b41040706b9dde9daf87bc113e9dd792a9eb54983a443c7a872f6fc164e4b1",
    "db_size_bytes": 445214720,
    "source_commit": None,
    "table_row_counts": {
        "ml_baseline_events_spycandidate": {"rows": 15546, "labeled": 12917},
        "ml_baseline_events_spycandidate_nextclose": {"rows": 15546, "labeled": 12431},
        "ml_live_events_spyclean": {"rows": 5252, "labeled": 4648},
        "ml_live_events_spyclean_nextclose": {"rows": 5252, "labeled": 4648},
    },
    "combined_labeled_same_close": 17491,
    "active_feature_variant": CANONICAL_ACTIVE_FEATURE_VARIANT,
    "audit_outputs": [
        "results/clean_candidate_audit_samefresh_20260723T144039Z",
        "results/clean_candidate_audit_nextclose_20260723T144039Z",
    ],
    "co_trade_definition": (
        "co_trade_count_5d_public_known = distinct OTHER politician identities "
        "(politician_name_key) who traded the same ticker within +/-5 calendar "
        "days and filed STRICTLY before this row's filing; counted over the "
        "cross-chamber, cross-source disclosure universe "
        "(ml_core.datasets.build_cotrade_universe), applied in "
        "ml_core.point_in_time.enrich_combined_history."
    ),
}

# --- PRESERVED, SUPERSEDED tables (kept for comparison; never overwrite) -----
# Original production headline inputs — known stale for live years.
PRODUCTION_TABLES = {"historical": "ml_baseline_events", "live": "ml_live_events"}

# 2026-07-12 corrected tables — SUPERSEDED by the canonical tables above, but
# preserved so old results remain reproducible and comparable.
FRESH_SAME_CLOSE_TABLES = {
    "historical": "ml_baseline_events_samefresh",
    "live": "ml_live_events_samefresh",
}
FRESH_NEXT_CLOSE_TABLES = {
    "historical": "ml_baseline_events_nextclose",
    "live": "ml_live_events_nextclose",
}


def db_fingerprint(db_path: str = DB_PATH) -> dict[str, object]:
    """Size, mtime, and full sha256 of the SQLite file (a few seconds)."""
    path = Path(db_path)
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return {
        "db_path": str(path),
        "size_bytes": path.stat().st_size,
        "mtime_utc": datetime.fromtimestamp(
            path.stat().st_mtime, tz=timezone.utc).isoformat(),
        "sha256": digest.hexdigest(),
    }


def run_stamp(
    *,
    tables: dict[str, str],
    db_path: str = DB_PATH,
    extra: dict | None = None,
    fingerprint: bool = True,
) -> dict[str, object]:
    """Provenance record for an analysis run: tables, row counts, DB identity."""
    conn = sqlite3.connect(db_path)
    counts = {
        name: int(conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
        for name, table in tables.items()
    }
    conn.close()
    stamp: dict[str, object] = {
        "generated_utc": datetime.now(tz=timezone.utc).isoformat(),
        "input_tables": tables,
        "input_row_counts": counts,
    }
    if fingerprint:
        stamp["db"] = db_fingerprint(db_path)
    else:
        stamp["db"] = {"db_path": db_path}
    if extra:
        stamp.update(extra)
    return stamp


def write_run_stamp(path: Path, stamp: dict[str, object]) -> None:
    path.write_text(json.dumps(stamp, indent=2))
