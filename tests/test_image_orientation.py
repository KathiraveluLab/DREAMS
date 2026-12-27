"""Photos must reach the image models upright, whatever their EXIF orientation."""

from io import BytesIO
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import requests
from PIL import Image

from dreams_app.core import embeddings
from dreams_app.core.extra import image_captioning

ORIENTATION_TAG = 0x0112
ROTATE_90_CW_TO_VIEW = 6


@pytest.fixture
def sideways_photo(tmp_path):
    """Blue over red as stored; blue on the right once turned upright."""
    img = Image.new("RGB", (400, 300), "red")
    img.paste("blue", (0, 0, 400, 150))
    exif = Image.Exif()
    exif[ORIENTATION_TAG] = ROTATE_90_CW_TO_VIEW
    path = tmp_path / "photo.png"
    img.save(path, exif=exif)
    return str(path)


def _assert_upright(img):
    assert img.size == (300, 400)
    pixels = np.asarray(img.convert("RGB"))
    assert pixels[200, 20].tolist() == [255, 0, 0]
    assert pixels[200, 280].tolist() == [0, 0, 255]


def _response(body):
    response = requests.Response()
    response.raw = BytesIO(body)
    return response


def test_captioning_loads_local_photo_upright(sideways_photo):
    _assert_upright(image_captioning.load_image(sideways_photo))


def test_captioning_loads_remote_photo_upright(sideways_photo):
    with open(sideways_photo, "rb") as f:
        response = _response(f.read())
    with patch.object(
        image_captioning.requests, "get", return_value=response
    ) as mock_get:
        img = image_captioning.load_image("https://example.org/photo.png")
    _assert_upright(img)
    assert response.raw.closed
    assert mock_get.call_args.kwargs["timeout"] == 10


def test_remote_response_is_closed_when_image_is_invalid():
    response = _response(b"not an image")
    with patch.object(image_captioning.requests, "get", return_value=response):
        with pytest.raises(OSError):
            image_captioning.load_image("https://example.org/photo.png")
    assert response.raw.closed


def test_image_embedding_uses_upright_photo(sideways_photo):
    seen = []

    class RecordingModel:
        def encode(self, img, **kwargs):
            seen.append(img.copy())
            return np.zeros(3)

    with patch.object(embeddings, "_get_image_model", return_value=RecordingModel()):
        embeddings.get_image_embedding(sideways_photo, "test-model")

    assert len(seen) == 1
    _assert_upright(seen[0])


def test_scene_classifier_receives_upright_photo(sideways_photo):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from dreams_app.core.extra import places365_classifier

    model = MagicMock(return_value=torch.zeros(1, 365))
    labels = [f"scene_{i}" for i in range(365)]
    with patch.object(
        places365_classifier, "_load_model", return_value=(model, labels)
    ):
        places365_classifier.classify_scene(sideways_photo)

    red, _, blue = model.call_args.args[0][0]
    assert red[112, 10] > blue[112, 10]
    assert blue[112, 213] > red[112, 213]


@pytest.mark.parametrize("exif", [b"Exif\0\0not a tiff header", b"Exif\0\0II*\0"])
def test_corrupt_exif_does_not_block_captioning(tmp_path, exif):
    path = tmp_path / "corrupt.png"
    Image.new("RGB", (40, 30), "red").save(path, exif=exif)
    assert image_captioning.load_image(str(path)).size == (40, 30)


def test_truncated_photo_is_not_reported_as_an_exif_problem(tmp_path, caplog):
    path = tmp_path / "truncated.jpg"
    Image.effect_noise((400, 300), 50).save(path)
    data = path.read_bytes()
    path.write_bytes(data[: len(data) // 2])

    with pytest.raises(OSError):
        image_captioning.load_image(str(path))

    assert "EXIF orientation" not in caplog.text
