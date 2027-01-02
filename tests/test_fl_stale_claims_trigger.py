"""Corrections left behind by a stopped round must count towards starting a new one."""

import datetime
from types import SimpleNamespace

import pytest

mongomock = pytest.importorskip("mongomock")

from flask import Flask

from dreams_app.app import fl_worker
from dreams_app.app.dashboard import main as dashboard

BATCH = 4


@pytest.fixture
def app():
    app = Flask(__name__)
    app.config["FL_BATCH_SIZE"] = BATCH
    app.mongo = mongomock.MongoClient()["dreams_test"]
    return app


@pytest.fixture
def rounds(monkeypatch):
    """Collect each started round instead of running it; calling one runs it to the end."""
    started = []

    def fake_thread(target, daemon):
        return SimpleNamespace(start=lambda: started.append(target))

    monkeypatch.setattr(dashboard, "threading", SimpleNamespace(Thread=fake_thread))
    return started


def _hours_ago(hours):
    return datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(
        hours=hours
    )


def _add_pending(app, count):
    app.mongo["posts"].insert_many(
        [{"corrected_label": "Hope", "is_fl_processed": False} for _ in range(count)]
    )


def _add_claimed(app, count, hours):
    app.mongo["posts"].insert_many(
        [
            {
                "corrected_label": "Hope",
                "is_fl_processed": "processing",
                "processing_started_at": _hours_ago(hours),
                "fl_round_id": "stopped-round",
            }
            for _ in range(count)
        ]
    )


def test_abandoned_claims_are_recovered_after_one_new_correction(
    app, rounds, monkeypatch
):
    def stop_before_training(_path):
        raise OSError("model config is unavailable")

    # Run the real worker up to the point where it has claimed its batch.
    for name in ("torch", "AutoModelForSequenceClassification", "AutoTokenizer"):
        monkeypatch.setattr(fl_worker, name, object())
    monkeypatch.setattr(
        fl_worker, "AutoConfig", SimpleNamespace(from_pretrained=stop_before_training)
    )
    posts = app.mongo["posts"]
    _add_claimed(app, BATCH, hours=1.1)
    _add_pending(app, 1)
    app.mongo["fl_training_lock"].insert_one(
        {"_id": "singleton", "is_running": True, "started_at": _hours_ago(3)}
    )

    dashboard._maybe_trigger_fl_training(app)
    assert len(rounds) == 1
    rounds[0]()

    assert posts.count_documents({"is_fl_processed": False}) == BATCH + 1
    assert posts.count_documents({"fl_round_id": "stopped-round"}) == 0


def test_abandoned_and_pending_corrections_are_counted_together(app, rounds):
    _add_claimed(app, BATCH - 2, hours=3)
    _add_pending(app, 1)
    dashboard._maybe_trigger_fl_training(app)
    assert rounds == []

    _add_pending(app, 1)
    dashboard._maybe_trigger_fl_training(app)
    assert len(rounds) == 1


def test_claims_of_a_recent_round_are_not_counted(app, rounds):
    _add_claimed(app, BATCH, hours=0.5)
    _add_pending(app, 1)

    dashboard._maybe_trigger_fl_training(app)

    assert rounds == []


def test_claims_without_a_start_time_are_not_counted(app, rounds):
    # The worker never resets these, so counting them would start a useless round every time.
    _add_claimed(app, BATCH, hours=3)
    app.mongo["posts"].update_many({}, {"$unset": {"processing_started_at": ""}})
    _add_pending(app, 1)

    dashboard._maybe_trigger_fl_training(app)

    assert rounds == []


def test_abandoned_claims_wait_while_the_lock_is_held(app, rounds):
    _add_claimed(app, BATCH, hours=1.5)
    _add_pending(app, 1)
    app.mongo["fl_training_lock"].insert_one(
        {"_id": "singleton", "is_running": True, "started_at": _hours_ago(1.5)}
    )

    dashboard._maybe_trigger_fl_training(app)

    assert rounds == []
