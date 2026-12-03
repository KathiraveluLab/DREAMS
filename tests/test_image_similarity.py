import numpy as np
from PIL import Image, ImageEnhance
import pytest

from dreams_app.core.extra.image_similarity import (
    compute_dhash,
    dhash_similarity,
    hamming_distance,
    is_near_duplicate,
)


def _scene(seed: int, size=(256, 192)) -> Image.Image:
    """Smooth random RGB image that stands in for a photograph."""
    rng = np.random.default_rng(seed)
    coarse = rng.integers(0, 256, size=(12, 16, 3), dtype=np.uint8)
    return Image.fromarray(coarse, "RGB").resize(size, Image.Resampling.BICUBIC)


def test_identical_images_hash_identically():
    img = _scene(1)
    assert compute_dhash(img) == compute_dhash(img.copy())
    assert dhash_similarity(compute_dhash(img), compute_dhash(img)) == 1.0


def test_hash_fits_in_hash_size_squared_bits():
    img = _scene(2)
    assert 0 <= compute_dhash(img) < 2**64
    assert 0 <= compute_dhash(img, hash_size=16) < 2**256


def test_resized_copy_is_near_duplicate():
    img = _scene(3)
    smaller = img.resize((img.width // 2, img.height // 2), Image.Resampling.LANCZOS)
    assert is_near_duplicate(compute_dhash(img), compute_dhash(smaller))


def test_recompressed_jpeg_is_near_duplicate(tmp_path):
    img = _scene(4)
    original, recompressed = tmp_path / "a.jpg", tmp_path / "b.jpg"
    img.save(original, "JPEG", quality=95)
    img.save(recompressed, "JPEG", quality=30)
    assert is_near_duplicate(compute_dhash(original), compute_dhash(recompressed))


def test_brightness_change_is_near_duplicate():
    img = _scene(5)
    brighter = ImageEnhance.Brightness(img).enhance(1.25)
    assert is_near_duplicate(compute_dhash(img), compute_dhash(brighter))


def test_different_scenes_are_not_near_duplicates():
    hash_a, hash_b = compute_dhash(_scene(6)), compute_dhash(_scene(7))
    assert not is_near_duplicate(hash_a, hash_b)
    assert dhash_similarity(hash_a, hash_b) < 0.85


def test_mirrored_image_is_not_a_near_duplicate():
    img = _scene(8)
    mirrored = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    assert not is_near_duplicate(compute_dhash(img), compute_dhash(mirrored))


def test_exif_orientation_is_applied_before_hashing(tmp_path):
    upright = _scene(9, size=(240, 160))
    physically_rotated = upright.transpose(Image.Transpose.ROTATE_90)

    exif = Image.Exif()
    exif[274] = 6
    tagged = tmp_path / "tagged.jpg"
    physically_rotated.save(tagged, "JPEG", quality=95, exif=exif)

    untagged = tmp_path / "untagged.jpg"
    upright.save(untagged, "JPEG", quality=95)

    distance = hamming_distance(compute_dhash(tagged), compute_dhash(untagged))
    assert distance <= 10


def test_accepts_path_string_and_open_file(tmp_path):
    img = _scene(10)
    path = tmp_path / "photo.png"
    img.save(path)
    expected = compute_dhash(img)
    assert compute_dhash(path) == expected
    assert compute_dhash(str(path)) == expected
    with open(path, "rb") as handle:
        assert compute_dhash(handle) == expected


def test_grayscale_and_palette_images_are_supported():
    img = _scene(11)
    assert isinstance(compute_dhash(img.convert("L")), int)
    assert isinstance(compute_dhash(img.convert("P")), int)


def test_hamming_distance_counts_differing_bits():
    assert hamming_distance(0b1010, 0b1010) == 0
    assert hamming_distance(0b1010, 0b0101) == 4
    assert hamming_distance(0, 2**64 - 1) == 64


def test_is_near_duplicate_threshold_is_inclusive():
    assert is_near_duplicate(0, 0b111, max_distance=3)
    assert not is_near_duplicate(0, 0b1111, max_distance=3)


def test_similarity_bounds():
    assert dhash_similarity(0, 0) == 1.0
    assert dhash_similarity(0, 2**64 - 1) == 0.0
    assert dhash_similarity(0, 2**256 - 1, hash_size=16) == 0.0


@pytest.mark.parametrize("hash_size", [0, 1, -3])
def test_invalid_hash_size_raises(hash_size):
    with pytest.raises(ValueError):
        compute_dhash(_scene(12), hash_size=hash_size)


def _horizontal_gradient(descending: bool) -> Image.Image:
    img = Image.new("L", (64, 64))
    for x in range(64):
        value = (63 - x) * 4 if descending else x * 4
        for y in range(64):
            img.putpixel((x, y), value)
    return img


def test_bit_is_set_when_left_pixel_is_brighter():
    assert compute_dhash(_horizontal_gradient(descending=True)) == 2**64 - 1
    assert compute_dhash(_horizontal_gradient(descending=False)) == 0


def test_high_bit_depth_images_are_near_duplicates_of_their_eight_bit_copy():
    eight_bit = _scene(13).convert("L")
    sixteen_bit = (
        eight_bit.convert("I").point(lambda value: value * 257).convert("I;16")
    )
    float_copy = eight_bit.convert("F")
    reference = compute_dhash(eight_bit)
    assert hamming_distance(compute_dhash(sixteen_bit), reference) <= 2
    assert hamming_distance(compute_dhash(float_copy), reference) <= 2


def test_flat_sixteen_bit_image_does_not_crash():
    flat = Image.new("I;16", (32, 32), 40000)
    assert compute_dhash(flat) == 0
