"""Fetch Chroma's embedding model archive up front, with retries.

Chroma downloads all-MiniLM-L6-v2 lazily, the first time anything is embedded, using an
`httpx.stream` with no retry budget. One slow chunk raises `ReadTimeout` and takes the whole
ingestion down with it — survivable on a laptop, fatal in a Docker build, which is what this
script exists for::

    python scripts/prefetch_model.py && python policy_store.py --reset

It writes the same archive to the same cache path Chroma would, so Chroma finds it already
there and goes straight to extracting it. The URL, the checksum, and the destination are all
read off the installed `ONNXMiniLM_L6_V2` rather than restated here, so a Chroma upgrade that
moves the model breaks this loudly at build time instead of quietly downloading the wrong
thing.

Nothing about this is ClaimPilot-specific and nothing here needs an API key: the embedder is
a local ONNX model, and the only network call is to Chroma's public model bucket.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

CHUNK_BYTES = 1 << 20
DEFAULT_ATTEMPTS = 5
DEFAULT_TIMEOUT_S = 120.0


@dataclass(frozen=True)
class ModelSource:
    """Where Chroma's default embedding model comes from and where it belongs.

    Attributes:
        url: The archive's download URL.
        sha256: The digest Chroma verifies the archive against.
        archive: Where Chroma looks for the archive on disk.
    """

    url: str
    sha256: str
    archive: Path


def model_source() -> ModelSource:
    """Read the model's location out of the installed Chroma.

    Returns:
        The URL, checksum, and cache path Chroma itself would use.

    Raises:
        RuntimeError: If the installed Chroma no longer exposes them, which means this
            script is out of date with the dependency rather than the network being slow.
    """
    from chromadb.utils.embedding_functions.onnx_mini_lm_l6_v2 import ONNXMiniLM_L6_V2

    try:
        return ModelSource(
            url=ONNXMiniLM_L6_V2.MODEL_DOWNLOAD_URL,
            sha256=ONNXMiniLM_L6_V2._MODEL_SHA256,
            archive=Path(ONNXMiniLM_L6_V2.DOWNLOAD_PATH) / ONNXMiniLM_L6_V2.ARCHIVE_FILENAME,
        )
    except AttributeError as error:  # pragma: no cover - only on a Chroma upgrade
        raise RuntimeError(
            "this Chroma does not expose its model download details; "
            f"update {__file__} to match it ({error})"
        ) from error


def digest(path: Path) -> str:
    """The SHA256 of a file, read in chunks so a large archive stays out of memory."""
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK_BYTES), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def download(source: ModelSource, *, attempts: int, timeout_s: float) -> None:
    """Download the archive, retrying, and verify it before putting it in place.

    The download lands on a temporary file and is only moved into the cache once its digest
    matches. A half-written archive at the real path would be worse than no archive at all:
    Chroma checks the digest, deletes the file, and downloads it again over the flaky path
    this script exists to avoid.

    Args:
        source: Where to fetch from and what to check.
        attempts: How many times to try before giving up.
        timeout_s: Per-read socket timeout.

    Raises:
        RuntimeError: If every attempt failed.
    """
    partial = source.archive.with_suffix(".partial")
    last_error: Exception | None = None

    for attempt in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(source.url, timeout=timeout_s) as response:
                with partial.open("wb") as handle:
                    shutil.copyfileobj(response, handle, CHUNK_BYTES)

            found = digest(partial)
            if found != source.sha256:
                raise RuntimeError(f"checksum mismatch: expected {source.sha256}, got {found}")

            partial.replace(source.archive)
            print(f"fetched {source.archive} ({source.archive.stat().st_size:,} bytes)")
            return
        except (OSError, urllib.error.URLError, RuntimeError) as error:
            last_error = error
            partial.unlink(missing_ok=True)
            print(f"attempt {attempt}/{attempts} failed: {error}", file=sys.stderr)
            if attempt < attempts:
                time.sleep(min(2**attempt, 30))

    raise RuntimeError(f"could not download {source.url} after {attempts} attempts: {last_error}")


def main(argv: Sequence[str] | None = None) -> int:
    """Fetch the model archive unless a verified copy is already cached."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--attempts", type=int, default=DEFAULT_ATTEMPTS)
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S)
    parser.add_argument(
        "--dest",
        default=None,
        help="Where to write the archive. Defaults to Chroma's own cache path.",
    )
    args = parser.parse_args(argv)

    source = model_source()
    if args.dest is not None:
        source = ModelSource(url=source.url, sha256=source.sha256, archive=Path(args.dest))
    source.archive.parent.mkdir(parents=True, exist_ok=True)

    if source.archive.exists() and digest(source.archive) == source.sha256:
        print(f"{source.archive} is already cached and verified")
        return 0

    download(source, attempts=args.attempts, timeout_s=args.timeout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
