from unittest.mock import patch

import pytest

from dreams_app.app import create_app


@pytest.mark.parametrize(
    "uri_config",
    [
        {},
        {"MONGO_URI": None},
        {"MONGO_URI": ""},
        {"MONGO_URI": "   "},
    ],
    ids=["missing", "none", "empty", "whitespace"],
)
def test_create_app_rejects_missing_or_blank_mongo_uri_before_client(
    tmp_path, uri_config
):
    test_config = {
        "TESTING": True,
        "SECRET_KEY": "test-secret",
        "MONGO_DB_NAME": "dreams_test",
        "UPLOAD_FOLDER": str(tmp_path / "uploads"),
        **uri_config,
    }

    with patch("dreams_app.app.MongoClient") as mongo_client, patch(
        "dreams_app.app.DreamsPipeline"
    ):
        with pytest.raises(
            RuntimeError, match="MONGO_URI must be set to a non-empty MongoDB URI"
        ):
            create_app(test_config=test_config)

    mongo_client.assert_not_called()
