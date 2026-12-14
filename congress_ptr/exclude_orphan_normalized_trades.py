"""Explicitly exclude orphan normalized trades that have no parent transaction.

Some ``trades_normalized`` rows point at a ``parsed_transaction_id`` that no
longer exists in ``parsed_transactions`` (the parent filing transaction was
never inserted or was removed). With ``exclude_reason IS NULL`` they are counted
as eligible, so:

- the integrity audit flags them as ``orphan_normalized_trade`` errors, and
- ``rebuild_trade_price_events`` aborts on ``_assert_no_orphan_normalized_trades``
  before it can produce a clean table.

There is no source evidence from which to reconstruct the missing filing, so the
only correct resolution is to RETAIN the row and mark it explicitly unresolved
with ``exclude_reason='orphan_missing_parsed_transaction'``. This never deletes a
row, never touches a row that has a valid parent, and never modifies an event
table -- it only stamps a documented exclusion reason on genuinely orphaned
source rows so downstream builders skip them and lineage stays complete.

Default is a DRY RUN that only reports. Pass ``--apply`` to write the reason.
"""
from __future__ import annotations

import argparse
import sqlite3

EXCLUDE_REASON = "orphan_missing_parsed_transaction"


def find_orphans(conn: sqlite3.Connection, *, chamber: str | None = None) -> list[tuple[int, int, str]]:
    """(id, parsed_transaction_id, chamber) for eligible rows with no parent."""
    clauses = ["tn.exclude_reason IS NULL", "pt.id IS NULL"]
    params: list[object] = []
    if chamber:
        clauses.append("tn.chamber = ?")
        params.append(chamber)
    where = " AND ".join(clauses)
    rows = conn.execute(
        f"""
        SELECT tn.id, tn.parsed_transaction_id, tn.chamber
        FROM trades_normalized tn
        LEFT JOIN parsed_transactions pt ON pt.id = tn.parsed_transaction_id
        WHERE {where}
        ORDER BY tn.id
        """,
        params,
    ).fetchall()
    return [(int(r[0]), r[1], r[2]) for r in rows]


def apply_exclusions(conn: sqlite3.Connection, ids: list[int]) -> int:
    """Stamp the documented reason on exactly the given orphan ids."""
    if not ids:
        return 0
    placeholders = ",".join("?" for _ in ids)
    cur = conn.execute(
        f"UPDATE trades_normalized SET exclude_reason = ? "
        f"WHERE id IN ({placeholders}) AND exclude_reason IS NULL",
        [EXCLUDE_REASON, *ids],
    )
    conn.commit()
    return cur.rowcount


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--db-path", default="data/ptr.db")
    p.add_argument("--chamber", default=None, help="Optional chamber filter (house/senate).")
    p.add_argument("--apply", action="store_true", help="Write exclude_reason. Without it, dry-run report only.")
    return p


def main() -> int:
    args = build_parser().parse_args()
    conn = sqlite3.connect(args.db_path)
    orphans = find_orphans(conn, chamber=args.chamber)
    print(f"orphan normalized trades (no parsed_transaction parent): {len(orphans)}")
    for tid, ptid, chamber in orphans:
        print(f"  trades_normalized.id={tid} chamber={chamber} missing parsed_transaction_id={ptid}")
    if not orphans:
        conn.close()
        print("Nothing to do.")
        return 0
    if not args.apply:
        conn.close()
        print(f"\nDRY RUN: re-run with --apply to set exclude_reason='{EXCLUDE_REASON}' on these rows.")
        return 0
    updated = apply_exclusions(conn, [tid for tid, _, _ in orphans])
    conn.close()
    print(f"\nAPPLIED: stamped exclude_reason on {updated} orphan row(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
