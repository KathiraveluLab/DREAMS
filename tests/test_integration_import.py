"""The import script dreams_integration/script.py."""

import importlib.util
import sys
import types
from pathlib import Path

import mongomock
import pytest
from gridfs import GridFS
from mongomock.gridfs import enable_gridfs_integration

SCRIPT = Path(__file__).parent.parent / "dreams_integration" / "script.py"


@pytest.fixture
def site(monkeypatch, tmp_path):
    """The script with an empty database and one sample on disk."""
    enable_gridfs_integration()
    database = mongomock.MongoClient().dreams
    db = types.ModuleType("app.db")
    db.users_col = database.users
    db.samples_col = database.samples
    db.results_col = database.results
    db.fs = GridFS(database)
    app = types.ModuleType("app")
    app.db = db
    monkeypatch.setitem(sys.modules, "app", app)
    monkeypatch.setitem(sys.modules, "app.db", db)

    spec = importlib.util.spec_from_file_location("dreams_integration_script", SCRIPT)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    monkeypatch.setattr(script, "DATA_DIR", str(tmp_path))

    folder = tmp_path / "person-01" / "sample-01"
    folder.mkdir(parents=True)
    (folder / "image.png").write_bytes(b"photo")
    (folder / "clip.mp3").write_bytes(b"sound")

    def files():
        return sorted(
            (f["filename"], db.fs.get(f["_id"]).read()) for f in database.fs.files.find()
        )

    return types.SimpleNamespace(
        db=db, folder=folder, files=files, run=script.migrate,
        sample=lambda: db.samples_col.find_one({"sample_id": "sample-01"}),
    )


def test_running_again_keeps_one_copy(site):
    site.run()
    first = site.sample()
    site.run()

    assert site.files() == [("clip.mp3", b"sound"), ("image.png", b"photo")]
    assert site.sample() == first


@pytest.mark.parametrize("new_photo", [b"other", b"a longer photo"])
def test_replaced_photo_is_removed(site, new_photo):
    site.run()
    (site.folder / "image.png").write_bytes(new_photo)
    site.run()

    assert site.files() == [("clip.mp3", b"sound"), ("image.png", new_photo)]
    assert site.db.fs.get(site.sample()["image_id"]).read() == new_photo


def test_only_the_used_photo_is_stored(site):
    (site.folder / "second.jpg").write_bytes(b"photo 2")
    site.run()
    site.run()

    assert len(site.files()) == 2


def test_photo_missing_from_the_database_is_stored_again(site):
    site.run()
    site.db.fs.delete(site.sample()["image_id"])
    site.run()

    assert site.db.fs.get(site.sample()["image_id"]).read() == b"photo"


def test_stored_photo_stays_when_it_is_not_on_this_machine(site):
    site.run()
    (site.folder / "image.png").unlink()
    site.run()

    assert ("image.png", b"photo") in site.files()
