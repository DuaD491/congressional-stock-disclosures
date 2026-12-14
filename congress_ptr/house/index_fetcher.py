import logging
import logging
import zipfile
from pathlib import Path
from typing import Optional

import requests

from .. import config
from ..utils import atomic_write_binary

logger = logging.getLogger(__name__)


def download_house_index(
    *,
    year: int,
    dest_dir: Path,
    session: requests.Session,
    timeout: int,
    index_url: Optional[str] = None,
    overwrite: bool = False,
) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    url = index_url or config.HOUSE_INDEX_URL_TEMPLATE.format(year=year)

    # Pick a local filename based on URL extension; default to zip for safety.
    suffix = Path(url).suffix.lower()
    default_name = f"house_index_{year}{suffix or '.zip'}"
    dest_path = dest_dir / default_name

    if dest_path.exists() and not overwrite:
        logger.info("Index already present at %s", dest_path)
        return _maybe_extract(dest_path)

    logger.info("Downloading House index for %s from %s", year, url)
    resp = session.get(url, stream=True, timeout=timeout)
    resp.raise_for_status()
    atomic_write_binary(dest_path, resp.raw)
    logger.info("Saved index to %s", dest_path)
    return _maybe_extract(dest_path)


def _maybe_extract(downloaded: Path) -> Path:
    """If the downloaded file is a ZIP, extract and return the first text-like member."""
    if not zipfile.is_zipfile(downloaded):
        return downloaded

    with zipfile.ZipFile(downloaded) as zf:
        members = zf.namelist()
        candidates = [m for m in members if m.lower().endswith((".csv", ".txt"))]
        target = candidates[0] if candidates else members[0]
        extracted_path = downloaded.parent / Path(target).name
        logger.info("Extracting %s from %s to %s", target, downloaded, extracted_path)
        zf.extract(target, path=downloaded.parent)
        # If extracted to a subdir, move into dest dir root for consistency.
        extracted_full = downloaded.parent / target
        if extracted_full != extracted_path:
            extracted_path.write_bytes(extracted_full.read_bytes())
            extracted_full.unlink()
        return extracted_path
