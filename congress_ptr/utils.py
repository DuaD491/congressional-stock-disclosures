import hashlib
import tempfile
from pathlib import Path
from typing import BinaryIO


def compute_sha256(path: Path, chunk_size: int = 8192) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_binary(dest_path: Path, stream: BinaryIO, chunk_size: int = 8192) -> None:
    """Write binary stream to dest atomically."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(delete=False, dir=dest_path.parent) as tmp:
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            tmp.write(chunk)
        temp_path = Path(tmp.name)
    temp_path.replace(dest_path)
