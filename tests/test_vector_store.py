import logging
import threading

import pytest

pytest.importorskip("chromadb")
from dreams_app.core.vector_store import VectorStore


def test_location_collection_is_created(tmp_path):
    store = VectorStore(persist_dir=str(tmp_path))
    assert "layer_2_semantic" in store.collections


def test_location_vector_is_stored(tmp_path):
    store = VectorStore(persist_dir=str(tmp_path))
    assert store.store_vector(
        "layer_2_semantic", "post-1", [0.0] * 384, {"location_test": "church"}
    ) is True


def test_unknown_collection_warn(tmp_path, caplog):
    store = VectorStore(persist_dir=str(tmp_path))
    
    with caplog.at_level(logging.WARNING):
        assert store.store_vector("no_such_collection", "x", [0.0] * 384) is False
    assert "no_such_collection" in caplog.text


def test_vector_store_is_lazy_until_first_use(tmp_path):
    target = tmp_path / "chroma_lazy"
    store = VectorStore(persist_dir=str(target))

    assert not target.exists()
    assert "layer_2_semantic" in store.collections
    assert target.is_dir()


def test_vector_store_handles_missing_chromadb(tmp_path, monkeypatch):
    import dreams_app.core.vector_store as vs_module

    target = tmp_path / "chroma_disabled"
    monkeypatch.setattr(vs_module, "chromadb", None)
    store = VectorStore(persist_dir=str(target))

    assert store.client is None
    assert store.collections == {}
    assert store.store_vector("layer_2_semantic", "post-1", [0.0] * 4) is False
    assert not target.exists()


def test_vector_store_recovers_after_failed_initialization(tmp_path):
    target = tmp_path / "chroma"
    target.write_text("a file where the directory should be")
    store = VectorStore(persist_dir=str(target))
    metadata = {"type": "caption"}
    assert store.store_vector("text_embeddings", "post-1", [0.0] * 4, metadata) is False

    target.unlink()

    assert store.store_vector("text_embeddings", "post-2", [0.0] * 4, metadata) is True


def test_second_caller_waits_for_initialization(tmp_path, monkeypatch):
    import dreams_app.core.vector_store as vs_module

    connecting = threading.Event()
    finish = threading.Event()
    real_client = vs_module.chromadb.PersistentClient

    def slow_client(path):
        connecting.set()
        assert finish.wait(timeout=10)
        return real_client(path=path)

    monkeypatch.setattr(vs_module.chromadb, "PersistentClient", slow_client)
    store = VectorStore(persist_dir=str(tmp_path))
    results = {}

    def write(doc_id):
        results[doc_id] = store.store_vector(
            "text_embeddings", doc_id, [0.0] * 4, {"type": "caption"}
        )

    first = threading.Thread(target=write, args=("post-1",))
    second = threading.Thread(target=write, args=("post-2",))
    first.start()
    assert connecting.wait(timeout=10)
    second.start()
    second.join(timeout=0.5)  # returns early only if it did not wait
    finish.set()
    first.join(timeout=10)
    second.join(timeout=10)

    assert results == {"post-1": True, "post-2": True}
