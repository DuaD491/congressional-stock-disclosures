"""Download the Kenneth French daily factor files into data/external/.

This script performs a web download and must be run by the user, not by an
agent. It fetches two official zip archives from the Kenneth French data
library, extracts the CSV inside each, and records provenance (source URL,
UTC time, sha256, size) beside the files:

- F-F_Research_Data_Factors_daily_CSV.zip  -> F-F_Research_Data_Factors_daily.CSV
  (columns Mkt-RF, SMB, HML, RF)
- F-F_Momentum_Factor_daily_CSV.zip        -> F-F_Momentum_Factor_daily.CSV
  (column Mom)

Existing files are never overwritten unless ``--force`` is passed. The
factor regression driver reads the extracted CSV files and their recorded
provenance; it does not download anything itself.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

BASE_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
FILES = (
    ("F-F_Research_Data_Factors_daily_CSV.zip", "F-F_Research_Data_Factors_daily.CSV"),
    ("F-F_Momentum_Factor_daily_CSV.zip", "F-F_Momentum_Factor_daily.CSV"),
)
PROVENANCE_NAME = "french_factors_provenance.json"


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def fetch_one(zip_name: str, csv_name: str, out_dir: Path, *, force: bool) -> dict:
    target = out_dir / csv_name
    if target.exists() and not force:
        raise SystemExit(
            f"refusing to overwrite existing file {target}; pass --force to replace"
        )
    url = BASE_URL + zip_name
    print(f"[fetch] downloading {url}", flush=True)
    with urllib.request.urlopen(url, timeout=120) as response:
        archive_bytes = response.read()
    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
        members = [m for m in archive.namelist() if m.lower().endswith(".csv")]
        if len(members) != 1:
            raise SystemExit(
                f"expected exactly one CSV member in {zip_name}, found {members}"
            )
        csv_bytes = archive.read(members[0])
    target.write_bytes(csv_bytes)
    print(f"[fetch] wrote {target} ({len(csv_bytes):,} bytes)", flush=True)
    return {
        "source_url": url,
        "zip_member": members[0],
        "saved_as": str(target),
        "downloaded_utc": datetime.now(timezone.utc).isoformat(),
        "zip_sha256": sha256_bytes(archive_bytes),
        "csv_sha256": sha256_bytes(csv_bytes),
        "csv_bytes": len(csv_bytes),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("data/external"))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    records = [
        fetch_one(zip_name, csv_name, args.out_dir, force=args.force)
        for zip_name, csv_name in FILES
    ]
    provenance_path = args.out_dir / PROVENANCE_NAME
    provenance_path.write_text(
        json.dumps({"files": records}, indent=2), encoding="utf-8"
    )
    print(f"[fetch] provenance recorded in {provenance_path}", flush=True)


if __name__ == "__main__":
    main()
