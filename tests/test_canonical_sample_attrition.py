import sqlite3

from canonical_sample_attrition import missing_reason_counts, source_summary


def _database() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    conn.execute(
        "CREATE TABLE events (filed_date TEXT, chamber TEXT, "
        "label_excess_20d REAL, excess_return_20d REAL, missing_reason TEXT)"
    )
    conn.executemany(
        "INSERT INTO events VALUES (?, ?, ?, ?, ?)",
        [
            ("2023-01-01", "house", 1.0, 0.02, None),
            ("2024-01-01", "senate", 0.0, -0.01, None),
            ("2023-02-01", "house", None, None, "missing stock price history"),
            ("2023-03-01", "house", None, None, "missing stock price history"),
        ],
    )
    return conn


def test_source_summary_applies_label_and_date_boundary() -> None:
    summary = source_summary(
        _database(),
        source="historical",
        table="events",
        boundary_sql="filed_date <= '2023-12-31'",
    )
    assert summary["source_rows"] == 4
    assert summary["labeled_rows_all_dates"] == 2
    assert summary["labeled_rows_in_model_boundary"] == 1
    assert summary["unlabeled_rows"] == 2


def test_missing_reason_counts_are_explicit() -> None:
    reasons = missing_reason_counts(
        _database(), source="historical", table="events"
    )
    assert reasons.to_dict("records") == [
        {
            "source": "historical",
            "reason": "missing stock price history",
            "rows": 2,
        }
    ]
