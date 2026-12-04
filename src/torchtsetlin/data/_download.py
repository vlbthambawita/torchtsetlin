"""Download-once, cache-forever helpers for the built-in benchmark datasets.

Files are fetched from their original sources on first use, checked against a pinned
SHA-256 and moved into place atomically, so an interrupted or corrupted download never
leaves a file that looks valid. Later uses read the processed cache and never touch the
network (the torchvision pattern).
"""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Optional, Union

__all__ = ["default_root", "download_url", "sha256sum"]

PathLike = Union[str, "os.PathLike[str]"]
_USER_AGENT = "torchtsetlin-datasets"
_CHUNK = 1 << 20


def default_root() -> Path:
    """Dataset root used when none is given: ``$TORCHTSETLIN_DATA`` or ``./data``."""
    return Path(os.environ.get("TORCHTSETLIN_DATA", "./data")).expanduser()


def sha256sum(path: PathLike) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(_CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def download_url(url: str, path: PathLike, sha256: Optional[str], retries: int = 3,
                 timeout: float = 60.0) -> Path:
    """Download ``url`` to ``path`` unless a file with the right checksum is already there.

    The data is streamed into a temporary file next to ``path``; it is renamed to ``path``
    only after the SHA-256 matched. A mismatch raises ``RuntimeError`` and leaves nothing
    behind.
    """
    path = Path(path)
    if path.exists() and (sha256 is None or sha256sum(path) == sha256):
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    last: Optional[BaseException] = None
    for attempt in range(retries):
        fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".part", dir=path.parent)
        try:
            with os.fdopen(fd, "wb") as out:
                req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    shutil.copyfileobj(resp, out, _CHUNK)
            if sha256 is not None:
                got = sha256sum(tmp)
                if got != sha256:
                    raise RuntimeError(
                        f"Checksum mismatch for {url}: expected sha256 {sha256}, got {got}. "
                        "The file was not saved."
                    )
            os.replace(tmp, path)
            return path
        except RuntimeError:
            raise
        except OSError as e:  # network errors (URLError is an OSError): retry
            last = e
            if attempt + 1 < retries:
                time.sleep(2.0 * (attempt + 1))
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)
    raise RuntimeError(f"Could not download {url}: {last}") from last
