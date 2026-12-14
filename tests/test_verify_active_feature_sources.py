import pandas as pd
import pytest

from verify_active_feature_sources import (
    load_official_vix,
    normalize_ticker_for_audit,
    parse_disclosed_amount,
)


@pytest.mark.parametrize(
    ("raw", "amount", "expected"),
    [
        ("AAPL $1,001 - $15,000", "", (1001.0, 15000.0, 8000.5)),
        ("MSFT $500.00", "", (500.0, 500.0, 500.0)),
        ("", "$50,001 - $100,000", (50001.0, 100000.0, 75000.5)),
        ("no amount", "", (None, None, None)),
    ],
)
def test_parse_disclosed_amount(raw, amount, expected):
    assert parse_disclosed_amount(raw, amount) == expected


def test_load_official_vix_rejects_missing_columns(tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame({"DATE": ["01/02/2020"]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="must contain"):
        load_official_vix(path)


def test_load_official_vix_rejects_duplicate_dates(tmp_path):
    path = tmp_path / "duplicate.csv"
    pd.DataFrame(
        {
            "DATE": ["01/02/2020", "01/02/2020"],
            "CLOSE": [12.0, 12.0],
        }
    ).to_csv(path, index=False)
    with pytest.raises(ValueError, match="duplicate dates"):
        load_official_vix(path)


def test_normalize_ticker_for_audit_handles_share_class_separator():
    assert normalize_ticker_for_audit(" brk.b ") == "BRK-B"
