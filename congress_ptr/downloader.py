import logging
import time
from pathlib import Path
from typing import Optional

import requests

from . import config
from .rate_limiter import RateLimiter
from .utils import atomic_write_binary, compute_sha256

logger = logging.getLogger(__name__)


class DownloadResult:
    def __init__(self, status: str, pdf_path: Optional[Path], sha256: Optional[str], error: Optional[str]):
        self.status = status
        self.pdf_path = pdf_path
        self.sha256 = sha256
        self.error = error


def build_house_pdf_url(year: int, doc_id: str) -> str:
    return config.HOUSE_PDF_URL_TEMPLATE.format(year=year, doc_id=doc_id)


def download_pdf(
    *,
    doc_id: str,
    year: int,
    dest_dir: Path,
    session: requests.Session,
    timeout: int,
    rate_limiter: RateLimiter,
    force: bool = False,
) -> DownloadResult:
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_path = dest_dir / f"{doc_id}.pdf"

    if dest_path.exists() and not force:
        logger.debug("Skipping existing PDF %s", dest_path)
        sha256 = compute_sha256(dest_path)
        return DownloadResult("downloaded", dest_path, sha256, None)

    url = build_house_pdf_url(year, doc_id)
    rate_limiter.wait()

    try:
        resp = session.get(url, stream=True, timeout=timeout)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Request failed for %s: %s", url, exc)
        return DownloadResult("failed", None, None, str(exc))

    if resp.status_code == 404:
        logger.info("PDF missing (404) for doc_id=%s year=%s", doc_id, year)
        return DownloadResult("missing", None, None, "404")

    if resp.status_code != 200:
        msg = f"Unexpected status {resp.status_code}"
        logger.warning("%s for %s", msg, url)
        return DownloadResult("failed", None, None, msg)

    try:
        atomic_write_binary(dest_path, resp.raw)
        sha256 = compute_sha256(dest_path)
        logger.info("Downloaded PDF for doc_id=%s year=%s to %s", doc_id, year, dest_path)
        return DownloadResult("downloaded", dest_path, sha256, None)
    except Exception as exc:  # noqa: BLE001
        logger.error("Failed to write PDF %s: %s", dest_path, exc)
        if dest_path.exists():
            dest_path.unlink(missing_ok=True)
        return DownloadResult("failed", None, None, str(exc))


def backoff_sleep(attempt: int, base: float = 0.5, factor: float = 2.0, max_sleep: float = 8.0) -> None:
    sleep_for = min(max_sleep, base * (factor ** max(attempt - 1, 0)))
    time.sleep(sleep_for)
