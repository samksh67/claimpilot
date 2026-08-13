"""Three sample damage photographs, drawn in pure Python.

The damage agent's riskiest code is the part nobody reads: opening a file, working out
what format it is, and base64-encoding it into a request. Testing that against fixtures
committed as binaries means the suite depends on blobs no reviewer can inspect, and the
Kaggle car-damage set the project will eventually use is not in the repository at all.

So the samples are generated. These are real PNG files — a viewer opens them, the magic
bytes are genuine, the encoder path is exercised end to end — and each one is a crude
picture of the damage its caption describes: a scuffed panel, a cracked corner, a kerbed
wheel. They prove the plumbing works. They are not a substitute for real photographs,
which is what `evals/run_damage_check.py` is for.

Written to disk as well as used in memory::

    python tests/sample_images.py data/photos/samples
"""

from __future__ import annotations

import struct
import sys
import zlib
from collections.abc import Callable
from pathlib import Path

from schemas import StrictModel

WIDTH = 160
HEIGHT = 120

Pixel = tuple[int, int, int]
Painter = Callable[[int, int], Pixel]

BODY = (176, 180, 186)
SHADOW = (108, 112, 118)
DARK = (38, 40, 44)
RUST = (146, 92, 54)
SKY = (206, 214, 224)


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    """One length-tag-data-CRC chunk of a PNG file."""
    return (
        struct.pack(">I", len(data))
        + tag
        + data
        + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    )


def png_bytes(painter: Painter, width: int = WIDTH, height: int = HEIGHT) -> bytes:
    """Render a picture into a valid 8-bit RGB PNG.

    Args:
        painter: Called with (x, y) for every pixel; returns its colour.
        width: Image width in pixels.
        height: Image height in pixels.

    Returns:
        The complete PNG file.
    """
    rows = b"".join(
        b"\x00" + bytes(channel for x in range(width) for channel in painter(x, y))
        for y in range(height)
    )
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", header)
        + _png_chunk(b"IDAT", zlib.compress(rows, 6))
        + _png_chunk(b"IEND", b"")
    )


def _front_bumper_scuff(x: int, y: int) -> Pixel:
    """A body panel with a long diagonal scuff through the paint."""
    if y < 24:
        return SKY
    if abs((x - y * 2) % 220 - 110) < 6 and 40 < y < 96:
        return SHADOW
    return BODY


def _rear_corner_crack(x: int, y: int) -> Pixel:
    """A corner panel split open, with the gap showing dark behind it."""
    if y < 20:
        return SKY
    edge = 70 + (y % 9) * 3
    if x > edge + 34:
        return SHADOW
    if edge < x <= edge + 34 and 36 < y < 92:
        return DARK
    return BODY


def _kerbed_wheel(x: int, y: int) -> Pixel:
    """A wheel: dark tyre, lighter rim, and a bright arc of kerb rash on the lip."""
    dx, dy = x - WIDTH // 2, y - HEIGHT // 2
    radius = (dx * dx + dy * dy) ** 0.5
    if radius > 54:
        return BODY
    if radius > 44:
        return DARK
    if radius > 36:
        return RUST if dx > 0 and dy > -10 else SHADOW
    return SHADOW if radius > 12 else DARK


class SamplePhoto(StrictModel):
    """One generated photograph and the caption that goes with it."""

    filename: str
    caption: str

    @property
    def stem(self) -> str:
        """The filename without its extension."""
        return Path(self.filename).stem


SAMPLE_PHOTOS: tuple[SamplePhoto, ...] = (
    SamplePhoto(
        filename="front_bumper_01.png",
        caption="Front bumper cover scuffed along its full width, paint abraded but not torn.",
    ),
    SamplePhoto(
        filename="rear_corner_02.png",
        caption="Rear bumper cover split at the corner and displaced inward, dark gap behind it.",
    ),
    SamplePhoto(
        filename="wheel_03.png",
        caption="Alloy wheel with kerb rash around the outer lip; tyre sidewall intact.",
    ),
)

_PAINTERS: dict[str, Painter] = {
    "front_bumper_01": _front_bumper_scuff,
    "rear_corner_02": _rear_corner_crack,
    "wheel_03": _kerbed_wheel,
}


def sample_bytes(sample: SamplePhoto) -> bytes:
    """Render one sample photograph."""
    return png_bytes(_PAINTERS[sample.stem])


def write_sample_photos(directory: Path) -> list[Path]:
    """Write the three sample photographs into a directory.

    Args:
        directory: Where to write them; created if it does not exist.

    Returns:
        The paths written, in order.
    """
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for sample in SAMPLE_PHOTOS:
        path = directory / sample.filename
        path.write_bytes(sample_bytes(sample))
        paths.append(path)
    return paths


if __name__ == "__main__":  # pragma: no cover - a hand tool
    target = Path(sys.argv[1] if len(sys.argv) > 1 else "data/photos/samples")
    for written in write_sample_photos(target):
        print(f"{written} ({written.stat().st_size:,} bytes)")
