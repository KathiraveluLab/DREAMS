"""``run_federated_round`` with a tiny real torch model: does the model learn?"""
import os
import zlib
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
mongomock = pytest.importorskip("mongomock")

from dreams_app.app import fl_worker

LABELS = {"Connectedness": 0, "Empowerment": 1, "Hope": 2, "Identity": 3, "Meaning": 4}
SIZE = 64
BATCH = 40


def _features(text):
    """A bag of words, so texts that share words look alike.

    The counts are scaled up so a tiny linear model can learn at the real learning rate.
    """
    vector = torch.zeros(SIZE)
    for word in text.lower().split():
        vector[zlib.crc32(word.encode()) % SIZE] += 10.0
    return vector


class TinyTokenizer:
    def __call__(self, texts, *args, **kwargs):
        texts = [texts] if isinstance(texts, str) else texts
        return {"features": torch.stack([_features(t) for t in texts])}

    def save_pretrained(self, path):
        os.makedirs(path, exist_ok=True)


class TinyModel(torch.nn.Module):
    base_model_prefix = "bert"

    def __init__(self):
        super().__init__()
        self.bert = torch.nn.Identity()
        self.classifier = torch.nn.Linear(SIZE, len(LABELS))
        torch.nn.init.zeros_(self.classifier.weight)
        torch.nn.init.zeros_(self.classifier.bias)

    def forward(self, features, labels=None):
        logits = self.classifier(features)
        loss = None if labels is None else torch.nn.functional.cross_entropy(logits, labels)
        return SimpleNamespace(logits=logits, loss=loss)

    def save_pretrained(self, path):
        os.makedirs(path, exist_ok=True)


@pytest.fixture
def run_round(monkeypatch, tmp_path):
    model = TinyModel()
    monkeypatch.setattr(fl_worker, "AutoConfig", SimpleNamespace(from_pretrained=lambda _p: SimpleNamespace(label2id=LABELS)))
    monkeypatch.setattr(fl_worker, "AutoTokenizer", SimpleNamespace(from_pretrained=lambda _p: TinyTokenizer()))
    monkeypatch.setattr(
        fl_worker, "AutoModelForSequenceClassification",
        SimpleNamespace(from_pretrained=lambda _p, num_labels: model),
    )
    # A bag of words cannot generalise to the real anchor sentences, so use one it is shown.
    monkeypatch.setattr(fl_worker, "ANCHOR_EXAMPLES", [fl_worker.REPLAY_EXAMPLES[0]] * 5)
    monkeypatch.setattr(fl_worker, "PRODUCTION_MODEL_DIR", str(tmp_path / "production"))
    monkeypatch.setattr(fl_worker, "TEMP_MODEL_DIR", str(tmp_path / "temp"))

    def run(corrections):
        client = mongomock.MongoClient()
        app = SimpleNamespace(mongo=client["dreams_test"], config={"FL_BATCH_SIZE": len(corrections)})
        app.app_context = lambda: _NullContext()
        app.mongo["posts"].insert_many(
            [{"caption": c, "corrected_label": l, "is_fl_processed": False} for c, l in corrections]
        )
        fl_worker.run_federated_round(app=app)
        return model, {d["fl_status"] for d in app.mongo["posts"].find()}

    return run


class _NullContext:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_a_round_changes_what_the_model_predicts(run_round):
    corrections = [(f"walked in the park {i}", "Hope") for i in range(BATCH)]

    model, statuses = run_round(corrections)

    assert statuses == {"trained"}
    unseen = TinyTokenizer()("walked in the park today")
    assert model(**unseen).logits.argmax().item() == LABELS["Hope"]


def test_a_round_that_does_worse_on_held_out_corrections_is_rejected(run_round, monkeypatch):
    scores = iter([8, 7])
    monkeypatch.setattr(fl_worker, "_count_correct", lambda *args: next(scores))
    monkeypatch.setattr(fl_worker, "validate_model", lambda *args: True)

    _, statuses = run_round([(f"walked in the park {i}", "Hope") for i in range(BATCH)])

    assert statuses == {"rejected"}


def test_replay_examples_do_not_include_the_anchor_sentences():
    anchors = {e["text"] for e in fl_worker.ANCHOR_EXAMPLES}
    assert not anchors & {e["text"] for e in fl_worker.REPLAY_EXAMPLES}
