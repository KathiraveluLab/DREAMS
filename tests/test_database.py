from contextlib import closing
from datetime import datetime, timezone
import gc
import sqlite3
import warnings

from dreams_app.core.database import SQLiteManager


def test_sqlite_manager_is_lazy_until_first_write(tmp_path):
    db_file = tmp_path / "nested" / "dreams.sqlite"
    manager = SQLiteManager(db_path=str(db_file))

    assert not db_file.parent.exists()
    assert not db_file.exists()

    ts = datetime(2026, 1, 15, 12, 30, tzinfo=timezone.utc)
    row_id = manager.insert_post("user-1", "/img/a.jpg", "sunny walk", ts, "positive", 0.92)

    assert row_id == 1
    assert db_file.is_file()

    with closing(sqlite3.connect(str(db_file))) as conn:
        rows = conn.execute(
            "SELECT user_id, image_path, caption, timestamp, sentiment_label, sentiment_score FROM posts"
        ).fetchall()

    assert rows == [("user-1", "/img/a.jpg", "sunny walk", ts.isoformat(), "positive", 0.92)]


def test_sqlite_manager_closes_connections_without_resource_warning(tmp_path):
    db_file = tmp_path / "dreams.sqlite"
    manager = SQLiteManager(db_path=str(db_file))
    ts = datetime(2026, 1, 15, 12, 30, tzinfo=timezone.utc)

    with warnings.catch_warnings():
        warnings.simplefilter("error", ResourceWarning)
        for i in range(3):
            row_id = manager.insert_post(
                f"user-{i}", f"/img/{i}.jpg", "caption", ts, "neutral", 0.5
            )
            assert row_id == i + 1
        gc.collect()


def test_sqlite_manager_supports_filename_without_parent_dir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    manager = SQLiteManager(db_path="local.sqlite")
    ts = datetime(2026, 1, 15, 12, 30, tzinfo=timezone.utc)

    assert manager.insert_post("u1", "/img/1.jpg", "hello", ts, "positive", 0.8) == 1
    assert (tmp_path / "local.sqlite").is_file()


def test_sqlite_manager_returns_minus_one_when_init_fails(tmp_path):
    # Passing an existing directory path as the SQLite file forces connect() to fail.
    manager = SQLiteManager(db_path=str(tmp_path))
    ts = datetime(2026, 1, 15, 12, 30, tzinfo=timezone.utc)

    assert manager.insert_post("u1", "/img/1.jpg", "hello", ts, "positive", 0.8) == -1
