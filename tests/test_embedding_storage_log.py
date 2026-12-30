import logging

import pytest

pytest.importorskip("chromadb")
from dreams_app.app.ingestion import routes
from dreams_app.core.vector_store import VectorStore

SUCCESS = "Embeddings stored in ChromaDB for post post-1"


def _store(monkeypatch, caplog, persist_dir, caption=None, image=None):
    monkeypatch.setattr(routes, "vector_store", VectorStore(persist_dir=str(persist_dir)))
    with caplog.at_level(logging.INFO):
        routes._store_embeddings_background("post-1", "user-1", caption, image)


def test_success_is_logged_when_embeddings_are_stored(tmp_path, monkeypatch, caplog):
    _store(monkeypatch, caplog, tmp_path, [0.0] * 4, [0.0] * 8)
    assert SUCCESS in caplog.text


@pytest.mark.parametrize("failed", ["caption", "image"])
def test_success_is_not_logged_when_an_embedding_is_not_stored(
    tmp_path, monkeypatch, caplog, failed
):
    embeddings = {"caption": [0.0] * 4, "image": [0.0] * 8}
    embeddings[failed] = ["not a number"]  # ChromaDB rejects it
    _store(monkeypatch, caplog, tmp_path, **embeddings)

    assert SUCCESS not in caplog.text
    assert "not stored in ChromaDB for post post-1" in caplog.text
