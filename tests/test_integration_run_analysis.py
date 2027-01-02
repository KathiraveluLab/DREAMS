"""The "Run Analysis" button of dreams_integration/app/app.py."""

import importlib.util
import json
import subprocess
import sys
import types
from pathlib import Path

import pytest
from gridfs.errors import NoFile

APP = Path(__file__).parent.parent / "dreams_integration" / "app" / "app.py"


class Collection:
    def __init__(self, *docs):
        self.docs = list(docs)

    def find(self, query=None):
        return [d for d in self.docs if all(d.get(k) == v for k, v in (query or {}).items())]

    def find_one(self, query):
        return next(iter(self.find(query)), None)

    def update_one(self, query, update, upsert=False):
        self.docs.append({**query, **update["$set"]})


class Files(dict):
    """GridFS with {id: (filename, content)}."""

    def get(self, file_id):
        if file_id not in self:
            raise NoFile(file_id)
        filename, content = self[file_id]
        return types.SimpleNamespace(filename=filename, read=lambda: content)


@pytest.fixture
def site(monkeypatch, tmp_path):
    """The app with one sample that is only in the database, and fake analysis scripts."""
    sample = {
        "person_id": "person-02",
        "sample_id": "sample-01",
        "transcript": "I felt calm by the river.",
        "description": "Fishing at the river",
        "image_id": "img",
    }
    db = types.ModuleType("db")
    db.users_col = Collection({"person_id": "person-02"})
    db.samples_col = Collection(sample)
    db.results_col = Collection()
    db.fs = Files(img=("River.JPG", b"photo"))
    monkeypatch.setitem(sys.modules, "db", db)

    spec = importlib.util.spec_from_file_location("dreams_integration_app", APP)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "DATA_DIR", str(tmp_path / "data"))

    site = types.SimpleNamespace(
        db=db, sample=sample, folder=tmp_path / "data" / "person-02" / "sample-01",
        inputs={}, failing=(),
    )

    def run_script(cmd, check):
        script = Path(cmd[1]).name
        if script in site.failing:
            raise subprocess.CalledProcessError(1, cmd)
        options = dict(zip(cmd[2::2], cmd[3::2]))
        Path(options.pop("--output")).write_text(json.dumps({"from": script}))
        site.inputs.update({name: Path(path).read_bytes() for name, path in options.items()})

    monkeypatch.setattr(module.subprocess, "run", run_script)

    def analyze(person="person-02"):
        client = module.app.test_client()
        client.post("/analyze", data={"person": person, "sample": "sample-01"})
        with client.session_transaction() as session:
            return session.get("_flashes", [])

    site.analyze = analyze
    return site


def test_sample_that_is_only_in_the_database_is_analyzed(site):
    assert site.analyze() == [("success", "Analysis complete.")]

    assert site.inputs == {
        "--transcript": b"I felt calm by the river.",
        "--description": b"Fishing at the river",
        "--image": b"photo",
    }
    result = site.db.results_col.find_one({"person_id": "person-02"})
    assert result["text_scores"] == {"from": "text_analysis.py"}
    assert result["image_scores"] == {"from": "image_analysis.py"}


def test_files_on_disk_are_used_as_they_are(site):
    site.folder.mkdir(parents=True)
    (site.folder / "clip-01.txt").write_text("Text on disk")
    (site.folder / "image-01.png").write_bytes(b"photo on disk")

    site.analyze()

    assert site.inputs["--transcript"] == b"Text on disk"
    assert site.inputs["--image"] == b"photo on disk"
    assert not (site.folder / "transcript.txt").exists()


def test_failed_script_is_not_reported_as_complete(site):
    site.failing = ("text_analysis.py",)

    assert site.analyze() == [("error", "Text analysis failed.")]
    # The image result is still saved
    assert "image_scores" in site.db.results_col.find_one({"person_id": "person-02"})


def test_sample_without_content_is_not_reported_as_complete(site):
    site.sample.update(transcript="", description="", image_id="deleted")

    assert site.analyze() == [("error", "Nothing to analyze: this sample has no text or image.")]


def test_unknown_sample_creates_no_folder(site, tmp_path):
    assert site.analyze(person="../outside") == [("error", "Sample not found.")]
    assert not (tmp_path / "outside").exists()
