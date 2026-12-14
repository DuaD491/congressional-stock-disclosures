"""Shared trade-size parsing.

Historical source rows mostly report ranges. A small subset reports a single
exact dollar amount. The legacy control treats those exact values as missing;
the explicit correction retains them as low=high=mid without changing ranges.
"""
from typing import Optional


def parse_trade_size(
    value: Optional[str], *, allow_single_exact: bool = False
) -> tuple[Optional[float], Optional[float], Optional[float]]:
    """Parse a disclosed amount into ``(low, high, midpoint)``."""
    if value is None or not str(value).strip():
        return None, None, None
    text = str(value).replace("$", "").replace(",", "").strip()
    if "-" not in text:
        if allow_single_exact:
            try:
                exact = float(text)
            except ValueError:
                return None, None, None
            return exact, exact, exact
        return None, None, None
    left, right = [part.strip() for part in text.split("-", 1)]
    try:
        low = float(left)
        high = float(right)
    except ValueError:
        return None, None, None
    return low, high, (low + high) / 2.0
