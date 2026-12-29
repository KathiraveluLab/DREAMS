"""Tests for DreamsPipeline.ingest_csv with blank cells and numeric-looking IDs."""

from unittest.mock import patch

import pytest

from dreams_app.core.pipeline import DreamsPipeline


def _ingest(tmp_path, csv_text):
    csv_path = tmp_path / "posts.csv"
    csv_path.write_text(csv_text)
    seen = []

    def fake_process(self, user_id, image_path, caption, timestamp_iso=None):
        seen.append((user_id, image_path, caption, timestamp_iso))
        return {
            "post_doc": {"timestamp": None, "sentiment": {"label": "neutral", "score": 1.0}},
            "caption_embedding": None,
            "image_embedding": None,
        }

    with patch.object(DreamsPipeline, "process_new_post", fake_process), \
         patch("dreams_app.core.database.db_manager") as db, \
         patch("dreams_app.core.vector_store.vector_store"):
        db.insert_post.return_value = 1
        DreamsPipeline().ingest_csv(str(csv_path))
    return seen, db


def test_blank_caption_is_passed_on_as_empty_text(tmp_path):
    seen, _ = _ingest(tmp_path, "user_id,image_path,caption\nu1,a.jpg,\n")

    assert seen == [("u1", "a.jpg", "", None)]


def test_rows_without_a_user_or_an_image_are_skipped(tmp_path):
    seen, db = _ingest(
        tmp_path,
        "user_id,image_path,caption\n"
        ",a.jpg,no user\n"
        "u1,,no image\n"
        "u2,b.jpg,complete\n",
    )

    assert seen == [("u2", "b.jpg", "complete", None)]
    assert db.insert_post.call_count == 1


def test_a_real_caption_is_unchanged(tmp_path):
    seen, _ = _ingest(
        tmp_path, "user_id,image_path,caption,timestamp\nu1,a.jpg,hello there,2026-01-01T10:00:00\n"
    )

    assert seen == [("u1", "a.jpg", "hello there", "2026-01-01T10:00:00")]


@pytest.mark.parametrize("extra_row", ["", ",c.jpg,missing user\n"])
def test_numeric_user_ids_keep_leading_zeros(tmp_path, extra_row):
    seen, db = _ingest(
        tmp_path,
        "user_id,image_path,caption\n"
        "001,a.jpg,first\n"
        "1,b.jpg,second\n" + extra_row,
    )

    assert [row[0] for row in seen] == ["001", "1"]
    stored_ids = [call.kwargs["user_id"] for call in db.insert_post.call_args_list]
    assert stored_ids == ["001", "1"]


@pytest.mark.parametrize("word", ["NA", "N/A", "None", "null"])
def test_words_that_pandas_reads_as_missing_are_kept(tmp_path, word):
    seen, _ = _ingest(
        tmp_path, f"user_id,image_path,caption\n{word},a.jpg,hello there\nu1,b.jpg,{word}\n"
    )

    assert seen == [(word, "a.jpg", "hello there", None), ("u1", "b.jpg", word, None)]


def test_numeric_captions_are_unchanged(tmp_path):
    seen, _ = _ingest(tmp_path, "user_id,image_path,caption\nu1,a.jpg,002\nu2,b.jpg,\n")

    assert [row[2] for row in seen] == ["002", ""]
