"""Near-duplicate image detection using a difference hash (dHash).

A dHash summarises an image by comparing neighbouring pixels of a small
grayscale copy, so re-saved, resized or lightly edited versions of the same
photo produce hashes that differ in only a few bits. It does not recognise
the same place photographed from a different position or at a different time.
"""

import logging
from os import PathLike
from typing import IO, Union

from PIL import Image, ImageOps

logger = logging.getLogger(__name__)

ImageSource = Union[str, PathLike, IO[bytes], Image.Image]

DEFAULT_HASH_SIZE = 8
DEFAULT_MAX_DISTANCE = 10


def compute_dhash(source: ImageSource, hash_size: int = DEFAULT_HASH_SIZE) -> int:
    """Compute a ``hash_size * hash_size``-bit difference hash of an image.

    Args:
        source: Image path, open binary file, or ``PIL.Image.Image``.
        hash_size: Number of rows and comparisons per row. Must be at least 2.

    Returns:
        The hash as a non-negative integer.

    Raises:
        ValueError: If ``hash_size`` is smaller than 2.
    """
    if hash_size < 2:
        raise ValueError("hash_size must be at least 2")

    if isinstance(source, Image.Image):
        return _dhash_from_image(source, hash_size)

    with Image.open(source) as img:
        return _dhash_from_image(img, hash_size)


def hamming_distance(hash_a: int, hash_b: int) -> int:
    """Return the number of bits in which two hashes differ."""
    return (hash_a ^ hash_b).bit_count()


def dhash_similarity(
    hash_a: int, hash_b: int, hash_size: int = DEFAULT_HASH_SIZE
) -> float:
    """Return similarity in [0, 1]: 1.0 for identical hashes, 0.0 for opposite."""
    n_bits = hash_size * hash_size
    return 1.0 - hamming_distance(hash_a, hash_b) / n_bits


def is_near_duplicate(
    hash_a: int, hash_b: int, max_distance: int = DEFAULT_MAX_DISTANCE
) -> bool:
    """Return True if two hashes differ in at most ``max_distance`` bits."""
    return hamming_distance(hash_a, hash_b) <= max_distance


def _to_grayscale(img: Image.Image) -> Image.Image:
    if img.mode.startswith("I;16"):
        img = img.convert("I")
    if img.mode in ("I", "F"):
        low, high = img.getextrema()
        if high <= low:
            return Image.new("L", img.size, 0)
        scale = 255.0 / (high - low)
        return img.point(lambda value: (value - low) * scale).convert("L")
    return img.convert("L")


def _dhash_from_image(img: Image.Image, hash_size: int) -> int:
    img.load()
    try:
        upright = ImageOps.exif_transpose(img)
    except Exception as e:
        logger.warning("Could not apply EXIF orientation for dHash: %s", e)
        upright = img
    gray = _to_grayscale(upright).resize(
        (hash_size + 1, hash_size), Image.Resampling.LANCZOS
    )
    pixels = gray.tobytes()
    stride = hash_size + 1

    bits = 0
    for row in range(hash_size):
        offset = row * stride
        for col in range(hash_size):
            bits = (bits << 1) | (pixels[offset + col] > pixels[offset + col + 1])
    return bits
