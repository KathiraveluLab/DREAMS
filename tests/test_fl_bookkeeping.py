"""Bookkeeping tests for ``fl_worker.run_federated_round``.

The ML stack is replaced by small fakes so the tests exercise only how a round
claims, finishes and releases correction documents in MongoDB.
"""
import datetime
import os
import shutil
import time
from types import SimpleNamespace

import pytest

mongomock = pytest.importorskip("mongomock")

from dreams_app.app import fl_worker

LABELS = {"Connectedness": 0, "Hope": 1, "Identity": 2, "Meaning": 3, "Empowerment": 4}
BATCH = 4


def _utcnow():
    return datetime.datetime.now(datetime.timezone.utc)


class FakeLoss:
    def backward(self):
        pass

    def item(self):
        return 0.0


class FakeParams:
    def parameters(self):
        return []


class FakeModel:
    base_model_prefix = "bert"

    def __init__(self, on_forward=None):
        self.bert = FakeParams()
        self.classifier = FakeParams()
        self.on_forward = on_forward

    def train(self):
        pass

    def __call__(self, **kwargs):
        if self.on_forward:
            self.on_forward()
        return SimpleNamespace(loss=FakeLoss())

    def save_pretrained(self, path):
        os.makedirs(path, exist_ok=True)


class FakeTokenizer:
    def __init__(self, seen_texts=None):
        self.seen_texts = seen_texts

    def __call__(self, texts, *args, **kwargs):
        if any(not isinstance(t, str) for t in texts):
            raise TypeError("tokenizer expects string inputs")
        if self.seen_texts is not None:
            self.seen_texts.extend(texts)
        return {}

    def save_pretrained(self, path):
        os.makedirs(path, exist_ok=True)


class FakeOptimizer:
    def __init__(self, *args, **kwargs):
        pass

    def zero_grad(self):
        pass

    def step(self):
        pass


@pytest.fixture
def worker(monkeypatch, tmp_path):
    """Patch fl_worker with a fake ML stack; ``state['on_forward']`` runs mid-training."""
    state = {"on_forward": None, "passed": True, "tokenized": []}
    fake_torch = SimpleNamespace(
        tensor=lambda values: values,
        optim=SimpleNamespace(AdamW=FakeOptimizer),
    )
    monkeypatch.setattr(fl_worker, "torch", fake_torch)
    # Bookkeeping tests look at which corrections reach the model, one pass each.
    monkeypatch.setattr(fl_worker, "REPLAY_EXAMPLES", [])
    monkeypatch.setattr(fl_worker, "EPOCHS", 1)
    monkeypatch.setattr(fl_worker, "AutoConfig", SimpleNamespace(from_pretrained=lambda _id: SimpleNamespace(label2id=LABELS)))
    monkeypatch.setattr(
        fl_worker,
        "AutoTokenizer",
        SimpleNamespace(from_pretrained=lambda _p: FakeTokenizer(state["tokenized"])),
    )
    monkeypatch.setattr(
        fl_worker,
        "AutoModelForSequenceClassification",
        SimpleNamespace(from_pretrained=lambda _p, num_labels: FakeModel(lambda: state["on_forward"] and state["on_forward"]())),
    )
    monkeypatch.setattr(fl_worker, "validate_model", lambda *a, **k: state["passed"])
    monkeypatch.setattr(fl_worker, "PRODUCTION_MODEL_DIR", str(tmp_path / "production"))
    monkeypatch.setattr(fl_worker, "TEMP_MODEL_DIR", str(tmp_path / "temp"))
    return state


@pytest.fixture
def app():
    app = SimpleNamespace(
        mongo=mongomock.MongoClient()["dreams_test"],
        config={"FL_BATCH_SIZE": BATCH},
    )
    app.app_context = lambda: _NullContext()
    return app


class _NullContext:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _add_corrections(posts, count=BATCH):
    return posts.insert_many(
        [{"caption": f"caption {i}", "corrected_label": "Hope", "is_fl_processed": False} for i in range(count)]
    ).inserted_ids


def test_unreadable_label_map_returns_corrections_to_the_queue(worker, app, monkeypatch):
    def unreachable(_path):
        raise OSError("model config is unavailable")

    monkeypatch.setattr(fl_worker, "AutoConfig", SimpleNamespace(from_pretrained=unreachable))
    posts = app.mongo["posts"]
    ids = _add_corrections(posts)

    fl_worker.run_federated_round(app=app)

    assert worker["tokenized"] == []
    for doc in posts.find({"_id": {"$in": ids}}):
        assert doc["is_fl_processed"] is False
        assert "fl_status" not in doc
        assert "fl_round_id" not in doc


@pytest.mark.parametrize("has_production_model", [False, True])
def test_label_ids_come_from_the_model_being_trained(worker, app, monkeypatch, has_production_model):
    if has_production_model:
        os.makedirs(fl_worker.PRODUCTION_MODEL_DIR)
    expected_path = fl_worker.PRODUCTION_MODEL_DIR if has_production_model else fl_worker.BASE_MODEL_ID
    requested, trained = [], []

    def load_config(path):
        requested.append(path)
        return SimpleNamespace(label2id={"Connectedness": 0, "Empowerment": 1, "Hope": 2, "Identity": 3, "Meaning": 4})

    def validate(_model, _tokenizer, samples, _label2id):
        trained.extend(samples)
        return True

    monkeypatch.setattr(fl_worker, "AutoConfig", SimpleNamespace(from_pretrained=load_config))
    monkeypatch.setattr(fl_worker, "validate_model", validate)
    _add_corrections(app.mongo["posts"])

    fl_worker.run_federated_round(app=app)

    assert requested == [expected_path]
    assert [label_id for _, label_id in trained] == [2] * BATCH


def test_finished_round_marks_claimed_posts_trained(worker, app):
    posts = app.mongo["posts"]
    ids = _add_corrections(posts)

    fl_worker.run_federated_round(app=app)

    docs = list(posts.find({"_id": {"$in": ids}}))
    assert all(d["is_fl_processed"] is True and d["fl_status"] == "trained" for d in docs)
    assert not any("fl_round_id" in d or "processing_started_at" in d for d in docs)


def test_rejected_round_is_recorded_on_the_posts(worker, app):
    worker["passed"] = False
    posts = app.mongo["posts"]
    ids = _add_corrections(posts)

    fl_worker.run_federated_round(app=app)

    assert {d["fl_status"] for d in posts.find({"_id": {"$in": ids}})} == {"rejected"}


def test_correction_made_during_training_stays_pending(worker, app):
    posts = app.mongo["posts"]
    ids = _add_corrections(posts)

    def user_recorrects_post():
        # Same update the /correct_chime route performs while a round is running.
        posts.update_one({"_id": ids[0]}, {"$set": {"corrected_label": "Meaning", "is_fl_processed": False}})
        worker["on_forward"] = None

    worker["on_forward"] = user_recorrects_post

    fl_worker.run_federated_round(app=app)

    recorrected = posts.find_one({"_id": ids[0]})
    assert recorrected["corrected_label"] == "Meaning"
    assert recorrected["is_fl_processed"] is False
    assert posts.count_documents({"_id": {"$in": ids[1:]}, "is_fl_processed": True}) == BATCH - 1


def test_failed_round_leaves_other_workers_claims_alone(worker, app, monkeypatch):
    posts = app.mongo["posts"]
    other = posts.insert_one(
        {
            "caption": "claimed elsewhere",
            "corrected_label": "Hope",
            "is_fl_processed": "processing",
            "fl_round_id": "another-worker",
            "processing_started_at": _utcnow(),
        }
    ).inserted_id
    ids = _add_corrections(posts)

    def boom():
        raise RuntimeError("training crashed")

    worker["on_forward"] = boom

    fl_worker.run_federated_round(app=app)

    assert posts.find_one({"_id": other})["is_fl_processed"] == "processing"
    assert posts.count_documents({"_id": {"$in": ids}, "is_fl_processed": False}) == BATCH


def test_claim_timestamp_is_utc_whatever_the_server_timezone(worker, app, monkeypatch):
    if not hasattr(time, "tzset"):
        pytest.skip("tzset is not available on this platform")
    monkeypatch.setenv("TZ", "America/Anchorage")
    time.tzset()
    try:
        posts = app.mongo["posts"]
        ids = _add_corrections(posts)
        seen = {}

        def capture_claim():
            seen["started"] = posts.find_one({"_id": ids[0]})["processing_started_at"]
            worker["on_forward"] = None

        worker["on_forward"] = capture_claim

        fl_worker.run_federated_round(app=app)

        started = seen["started"]
        if started.tzinfo is None:
            started = started.replace(tzinfo=datetime.timezone.utc)
        assert abs((_utcnow() - started).total_seconds()) < 60
    finally:
        monkeypatch.undo()
        time.tzset()


def test_stale_claims_are_released_even_in_a_negative_utc_offset(worker, app, monkeypatch):
    """A claim made seconds ago must not look an hour old to the stale-claim cleanup."""
    if not hasattr(time, "tzset"):
        pytest.skip("tzset is not available on this platform")
    monkeypatch.setenv("TZ", "America/Anchorage")
    time.tzset()
    try:
        posts = app.mongo["posts"]
        fresh = posts.insert_one(
            {
                "caption": "just claimed",
                "corrected_label": "Hope",
                "is_fl_processed": "processing",
                "fl_round_id": "another-worker",
                "processing_started_at": _utcnow() - datetime.timedelta(minutes=2),
            }
        ).inserted_id
        stale = posts.insert_one(
            {
                "caption": "abandoned",
                "corrected_label": "Hope",
                "is_fl_processed": "processing",
                "fl_round_id": "crashed-worker",
                "processing_started_at": _utcnow() - datetime.timedelta(hours=2),
            }
        ).inserted_id

        fl_worker.run_federated_round(app=app)  # fewer than BATCH pending, so it only cleans up

        assert posts.find_one({"_id": fresh})["is_fl_processed"] == "processing"
        assert posts.find_one({"_id": stale})["is_fl_processed"] is False
    finally:
        monkeypatch.undo()
        time.tzset()


def test_unrecognized_labels_and_missing_captions_are_skipped(worker, app):
    posts = app.mongo["posts"]
    ids = posts.insert_many(
        [
            {"caption": "valid one", "corrected_label": "Hope", "is_fl_processed": False},
            {"caption": "valid two", "corrected_label": "Meaning", "is_fl_processed": False},
            {"caption": "bad label", "corrected_label": "UnknownLabel", "is_fl_processed": False},
            {"caption": None, "corrected_label": "Hope", "is_fl_processed": False},
        ]
    ).inserted_ids

    fl_worker.run_federated_round(app=app)

    assert sorted(worker["tokenized"]) == ["valid one", "valid two"]
    for doc_id in ids[:2]:
        doc = posts.find_one({"_id": doc_id})
        assert doc["is_fl_processed"] is True
        assert doc["fl_status"] == "trained"
        assert "fl_round_id" not in doc and "processing_started_at" not in doc

    for doc_id in ids[2:]:
        doc = posts.find_one({"_id": doc_id})
        assert doc["is_fl_processed"] is True
        assert doc["fl_status"] == "skipped"
        assert "fl_round_id" not in doc and "processing_started_at" not in doc


def test_round_exits_cleanly_when_all_claimed_posts_are_skipped(worker, app):
    posts = app.mongo["posts"]
    ids = posts.insert_many(
        [
            {"caption": "none label", "corrected_label": "None", "is_fl_processed": False},
            {"caption": "bad label", "corrected_label": "Invalid", "is_fl_processed": False},
            {"caption": None, "corrected_label": "Hope", "is_fl_processed": False},
            {"caption": "   ", "corrected_label": "Identity", "is_fl_processed": False},
        ]
    ).inserted_ids

    fl_worker.run_federated_round(app=app)

    assert worker["tokenized"] == []
    docs = list(posts.find({"_id": {"$in": ids}}))
    assert all(d["is_fl_processed"] is True and d["fl_status"] == "skipped" for d in docs)
    assert not any("fl_round_id" in d or "processing_started_at" in d for d in docs)


def test_unhashable_corrected_labels_are_skipped_without_type_error(worker, app):
    posts = app.mongo["posts"]
    ids = posts.insert_many(
        [
            {"caption": "valid post", "corrected_label": "Hope", "is_fl_processed": False},
            {"caption": "list label", "corrected_label": ["Hope"], "is_fl_processed": False},
            {"caption": "dict label", "corrected_label": {"label": "Hope"}, "is_fl_processed": False},
            {"caption": "int label", "corrected_label": 123, "is_fl_processed": False},
        ]
    ).inserted_ids

    fl_worker.run_federated_round(app=app)

    assert sorted(worker["tokenized"]) == ["valid post"]
    trained = posts.find_one({"_id": ids[0]})
    assert trained["is_fl_processed"] is True and trained["fl_status"] == "trained"

    for doc_id in ids[1:]:
        doc = posts.find_one({"_id": doc_id})
        assert doc["is_fl_processed"] is True
        assert doc["fl_status"] == "skipped"
        assert "fl_round_id" not in doc and "processing_started_at" not in doc


def _add_production_model(marker):
    """A production model that can be told apart from the one the round saves."""
    os.makedirs(fl_worker.PRODUCTION_MODEL_DIR, exist_ok=True)
    marker_path = os.path.join(fl_worker.PRODUCTION_MODEL_DIR, marker)
    open(marker_path, "w").close()
    return marker_path


def _backups():
    models_dir, name = os.path.split(fl_worker.PRODUCTION_MODEL_DIR)
    return [entry for entry in os.listdir(models_dir) if entry.startswith(name + "_backup")]


@pytest.fixture
def stuck_backups(monkeypatch):
    """Backups cannot be deleted while ``state['stuck']`` is True."""
    state = {"stuck": True}
    real_rmtree = shutil.rmtree

    def rmtree(path, *args, **kwargs):
        if state["stuck"] and "_backup" in os.path.basename(path):
            raise PermissionError(f"cannot delete {path}")
        return real_rmtree(path, *args, **kwargs)

    monkeypatch.setattr(fl_worker.shutil, "rmtree", rmtree)
    return state


def test_corrections_are_finished_when_the_backup_cannot_be_deleted(worker, app, stuck_backups):
    old_model = _add_production_model("old")
    posts = app.mongo["posts"]
    _add_corrections(posts)

    fl_worker.run_federated_round(app=app)

    assert os.path.isdir(fl_worker.PRODUCTION_MODEL_DIR)
    assert not os.path.exists(old_model)
    assert posts.count_documents({"is_fl_processed": True, "fl_status": "trained"}) == BATCH


def test_stuck_backup_does_not_block_the_next_model(worker, app, stuck_backups):
    _add_production_model("old")
    posts = app.mongo["posts"]
    _add_corrections(posts)
    fl_worker.run_federated_round(app=app)
    first_model = _add_production_model("first")
    _add_corrections(posts)

    fl_worker.run_federated_round(app=app)

    assert not os.path.exists(first_model)
    assert posts.count_documents({"is_fl_processed": True}) == 2 * BATCH


def test_leftover_backups_are_deleted_by_a_later_round(worker, app, stuck_backups):
    _add_production_model("old")
    posts = app.mongo["posts"]
    _add_corrections(posts)
    fl_worker.run_federated_round(app=app)
    assert _backups()

    stuck_backups["stuck"] = False
    _add_corrections(posts)
    fl_worker.run_federated_round(app=app)

    assert _backups() == []


def test_backup_made_by_hand_is_kept(worker, app):
    _add_production_model("old")
    manual_backup = fl_worker.PRODUCTION_MODEL_DIR + "_backup_before_study"
    os.makedirs(manual_backup)
    _add_corrections(app.mongo["posts"])

    fl_worker.run_federated_round(app=app)

    assert _backups() == [os.path.basename(manual_backup)]


def test_failed_swap_restores_the_old_model_and_requeues(worker, app, monkeypatch):
    old_model = _add_production_model("old")
    posts = app.mongo["posts"]
    _add_corrections(posts)
    real_rename = os.rename

    def rename(src, dst):
        if src == fl_worker.TEMP_MODEL_DIR:
            raise OSError("cannot move the new model")
        real_rename(src, dst)

    monkeypatch.setattr(fl_worker.os, "rename", rename)

    fl_worker.run_federated_round(app=app)

    assert os.path.exists(old_model)
    assert posts.count_documents({"is_fl_processed": False}) == BATCH
