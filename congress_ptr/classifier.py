import re
from dataclasses import dataclass
from typing import Optional


@dataclass
class AssetClassification:
    asset_class: str
    is_equity: bool


def classify_asset(asset_text: Optional[str], raw_line: Optional[str] = None) -> AssetClassification:
    """Classify assets using simple keyword rules.

    Current rule: if the combined text contains the tag "[ST]" (common stock),
    mark as stock/equity. Crypto is recognized explicitly but is not equity.
    Other asset classes remain excluded from the thesis ML dataset.
    """
    text = " ".join(filter(None, [asset_text, raw_line])).lower()
    if "preferred" in text:
        return AssetClassification(asset_class="preferred_stock", is_equity=False)
    if "partnership" in text:
        return AssetClassification(asset_class="partnership_unit", is_equity=False)
    if "[ct]" in text:
        return AssetClassification(asset_class="crypto", is_equity=False)
    if "[st]" in text:
        return AssetClassification(asset_class="stock", is_equity=True)
    if "common stock" in text:
        return AssetClassification(asset_class="stock", is_equity=True)
    if re.search(r"\|\s*stock\s*\|", text):
        return AssetClassification(asset_class="stock", is_equity=True)
    return AssetClassification(asset_class="other", is_equity=False)
