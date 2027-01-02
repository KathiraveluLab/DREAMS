"""Tests for identical-upload skipping and near-duplicate flagging in POST /api/upload."""

import io
import os
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

import mongomock
import numpy as np
import pytest
from PIL import Image, ImageOps

ROUTES = "dreams_app.app.ingestion.routes"


def _scene_image(seed: int, size=(128, 128)) -> Image.Image:
    rng = np.random.default_rng(seed)
    # Build a smooth gradient + textured pattern so distinct seeds produce distinct dHashes.
    x = np.linspace(0, 1, size[0])
    y = np.linspace(0, 1, size[1])
    grid_x, grid_y = np.meshgrid(x, y)
    base = (
        rng.uniform(0.3, 1.0) * grid_x
        + rng.uniform(0.3, 1.0) * grid_y
        + rng.uniform(0.0, 0.5) * np.sin(grid_x * rng.uniform(3, 10))
        + rng.uniform(0.0, 0.5) * np.cos(grid_y * rng.uniform(3, 10))
    )
    normalized = (base - base.min()) / max(base.max() - base.min(), 1e-6)
    arr = np.stack(
        [
            (normalized * 255).astype(np.uint8),
            ((1.0 - normalized) * 200).astype(np.uint8),
            ((normalized * 180 + 40) % 255).astype(np.uint8),
        ],
        axis=-1,
    )
    return Image.fromarray(arr, mode="RGB")


def _encode_image(img: Image.Image, fmt: str = "PNG", **save_kwargs) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format=fmt, **save_kwargs)
    return buf.getvalue()


@pytest.fixture
def upload_env(app):
    """Configure an isolated upload client backed by an in-memory mongomock DB."""
    app.config["LOGIN_DISABLED"] = True
    mongo_db = mongomock.MongoClient()["dreams_test"]
    app.mongo = mongo_db

    pipeline = MagicMock()

    def fake_process_new_post(user_id, image_path, caption, timestamp):
        return {
            "post_doc": {
                "user_id": user_id,
                "image_path": image_path,
                "caption": caption,
                "timestamp": datetime.now(timezone.utc),
                "sentiment": {"label": "neutral"},
            }
        }

    pipeline.process_new_post.side_effect = fake_process_new_post
    app.dreams_pipeline = pipeline

    with patch(f"{ROUTES}.get_image_caption", return_value="a caption"), \
         patch(f"{ROUTES}.get_chime_category", return_value=None), \
         patch(f"{ROUTES}.extract_gps_from_image", return_value=None):
        yield app, mongo_db, pipeline


def _post_image(app, participant_id: str, raw_bytes: bytes, filename: str = "photo.png"):
    fake_user = MagicMock(participant_id=participant_id, role="participant")
    fake_user.get_id.return_value = participant_id
    with patch(f"{ROUTES}.current_user", fake_user, create=True):
        return app.test_client().post(
            "/api/upload",
            data={
                "caption": "my photo",
                "image": (io.BytesIO(raw_bytes), filename),
            },
            content_type="multipart/form-data",
        )


def test_identical_upload_is_skipped_without_saving_file_or_running_pipeline(upload_env):
    app, mongo_db, pipeline = upload_env
    raw = _encode_image(_scene_image(1), "PNG")

    first = _post_image(app, "user-a", raw, "first.png")
    assert first.status_code == 201
    first_body = first.get_json()
    assert first_body["is_near_duplicate"] is False
    assert "near_duplicate_of" not in first_body
    assert len(os.listdir(app.config["UPLOAD_FOLDER"])) == 1
    assert mongo_db["posts"].count_documents({}) == 1

    second = _post_image(app, "user-a", raw, "second.png")
    assert second.status_code == 200
    second_body = second.get_json()
    assert second_body["skipped"] is True
    assert second_body["duplicate_of"] == first_body["post_id"]
    assert len(os.listdir(app.config["UPLOAD_FOLDER"])) == 1
    assert mongo_db["posts"].count_documents({}) == 1
    assert pipeline.process_new_post.call_count == 1


def test_near_duplicate_upload_is_saved_with_flag(upload_env):
    app, mongo_db, pipeline = upload_env
    original = _scene_image(2)
    resized_copy = original.resize((96, 96), Image.Resampling.LANCZOS)

    first = _post_image(app, "user-a", _encode_image(original, "PNG"), "orig.png")
    assert first.status_code == 201
    first_id = first.get_json()["post_id"]

    second = _post_image(
        app, "user-a", _encode_image(resized_copy, "JPEG", quality=85), "copy.jpg"
    )
    assert second.status_code == 201
    second_body = second.get_json()
    assert second_body["is_near_duplicate"] is True
    assert second_body["near_duplicate_of"] == first_id
    assert mongo_db["posts"].count_documents({}) == 2
    assert pipeline.process_new_post.call_count == 2

    stored_docs = list(mongo_db["posts"].find({"user_id": "user-a"}))
    flagged = [d for d in stored_docs if d.get("is_near_duplicate")]
    assert len(flagged) == 1
    assert flagged[0]["near_duplicate_of"] == first_id
    assert isinstance(flagged[0]["image_dhash"], str)
    assert isinstance(flagged[0]["image_sha256"], str)


def test_distinct_photos_are_not_flagged(upload_env):
    app, mongo_db, _ = upload_env
    img_a = _scene_image(3)
    img_b = ImageOps.mirror(img_a)

    first = _post_image(app, "user-a", _encode_image(img_a, "PNG"), "a.png")
    second = _post_image(app, "user-a", _encode_image(img_b, "PNG"), "b.png")

    assert first.status_code == 201
    assert second.status_code == 201
    assert second.get_json()["is_near_duplicate"] is False
    assert "near_duplicate_of" not in second.get_json()
    assert mongo_db["posts"].count_documents({}) == 2


def test_duplicate_detection_is_scoped_to_each_participant(upload_env):
    app, mongo_db, _ = upload_env
    raw = _encode_image(_scene_image(5), "PNG")

    resp_a = _post_image(app, "user-a", raw, "a.png")
    resp_b = _post_image(app, "user-b", raw, "b.png")

    assert resp_a.status_code == 201
    assert resp_b.status_code == 201
    assert resp_b.get_json()["is_near_duplicate"] is False
    assert mongo_db["posts"].count_documents({}) == 2


def test_upload_ignores_malformed_stored_dhash_in_existing_posts(upload_env):
    app, mongo_db, _ = upload_env
    mongo_db["posts"].insert_one({
        "user_id": "user-a",
        "image_dhash": "not-valid-hex",
    })

    resp = _post_image(app, "user-a", _encode_image(_scene_image(7), "PNG"), "a.png")
    assert resp.status_code == 201
    assert resp.get_json()["is_near_duplicate"] is False


def test_corrupt_exif_still_uploads_and_computes_dhash(upload_env):
    app, mongo_db, _ = upload_env
    raw = _encode_image(_scene_image(9), "PNG", exif=b"Exif\0\0not a tiff header")

    resp = _post_image(app, "user-a", raw, "corrupt_exif.png")
    assert resp.status_code == 201
    stored = mongo_db["posts"].find_one({"user_id": "user-a"})
    assert len(stored["image_dhash"]) == 16
