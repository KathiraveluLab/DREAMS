"""The training lock must only be released by the round that holds it."""

import datetime
from types import SimpleNamespace

import pytest

mongomock = pytest.importorskip("mongomock")

from flask import Flask

from dreams_app.app import fl_worker
from dreams_app.app.dashboard import main as dashboard

BATCH = 2


@pytest.fixture
def app():
    app = Flask(__name__)
    app.config["FL_BATCH_SIZE"] = BATCH
    app.mongo = mongomock.MongoClient()["dreams_test"]
    app.mongo["posts"].insert_many(
        [{"corrected_label": "Hope", "is_fl_processed": False} for _ in range(BATCH)]
    )
    return app


@pytest.fixture
def rounds(monkeypatch):
    """Collect each started round instead of running it; calling one runs it to the end."""
    started = []

    def fake_thread(target, daemon):
        return SimpleNamespace(start=lambda: started.append(target))

    monkeypatch.setattr(dashboard, "threading", SimpleNamespace(Thread=fake_thread))
    monkeypatch.setattr(fl_worker, "run_federated_round", lambda app: None)
    return started


def _expire_lock(lock):
    started_at = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(
        hours=3
    )
    lock.update_one({"_id": "singleton"}, {"$set": {"started_at": started_at}})


def test_late_round_does_not_release_the_lock_of_a_newer_round(app, rounds):
    lock = app.mongo["fl_training_lock"]
    dashboard._maybe_trigger_fl_training(app)
    _expire_lock(lock)
    dashboard._maybe_trigger_fl_training(app)
    first_round, second_round = rounds

    first_round()

    assert lock.find_one()["is_running"] is True
    dashboard._maybe_trigger_fl_training(app)
    assert len(rounds) == 2

    second_round()

    assert lock.find_one()["is_running"] is False


@pytest.mark.parametrize("fails", [False, True])
def test_round_releases_its_own_lock(app, rounds, monkeypatch, fails):
    def run(app):
        if fails:
            raise RuntimeError("training failed")

    monkeypatch.setattr(fl_worker, "run_federated_round", run)
    dashboard._maybe_trigger_fl_training(app)
    assert app.mongo["fl_training_lock"].find_one()["is_running"] is True

    rounds[0]()

    assert app.mongo["fl_training_lock"].find_one()["is_running"] is False
    dashboard._maybe_trigger_fl_training(app)
    assert len(rounds) == 2
