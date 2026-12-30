import importlib
import json
import sys
import types
from unittest.mock import MagicMock

import pytest


class _Chunk:
    def __init__(self, text):
        self.text = text


@pytest.fixture
def llms(monkeypatch):
    """Import llms with a stand-in for google.genai, which may not be installed."""
    genai = types.ModuleType("google.genai")
    genai.types = types.SimpleNamespace(
        Content=MagicMock(),
        Part=MagicMock(),
        GenerateContentConfig=MagicMock(),
        ThinkingConfig=MagicMock(),
        Tool=MagicMock(),
        GoogleSearch=MagicMock(),
    )
    genai.Client = MagicMock()
    google = types.ModuleType("google")
    google.genai = genai
    monkeypatch.setitem(sys.modules, "google", google)
    monkeypatch.setitem(sys.modules, "google.genai", genai)
    monkeypatch.delitem(sys.modules, "dreams_app.core.extra.llms", raising=False)
    module = importlib.import_module("dreams_app.core.extra.llms")
    yield module, genai
    sys.modules.pop("dreams_app.core.extra.llms", None)


def test_generate_skips_stream_chunks_without_text(llms):
    module, genai = llms
    payload = {"positive": [{"theme": "Family", "meaning": "Close ties."}], "negative": []}
    genai.Client.return_value.models.generate_content_stream.return_value = iter([
        _Chunk(json.dumps(payload)[:20]),
        _Chunk(None),
        _Chunk(json.dumps(payload)[20:]),
        _Chunk(None),
    ])
    collection = MagicMock()

    data = module.generate("u1", ["family"], ["loss"], collection)

    assert data == payload
    collection.update_one.assert_called_once_with(
        {"user_id": "u1"}, {"$set": {"data": payload}}, upsert=True
    )


def test_generate_returns_empty_without_calling_api_when_keywords_empty(llms):
    module, genai = llms
    collection = MagicMock()

    data = module.generate("u1", [], [], collection)

    assert data == {"positive": [], "negative": []}
    genai.Client.assert_not_called()
    collection.update_one.assert_not_called()


def test_generate_extracts_json_from_fenced_and_prose_responses(llms):
    module, genai = llms
    payload = {
        "positive": [{"theme": "Nature", "meaning": "Finds calm outdoors."}],
        "negative": [{"theme": "Isolation", "meaning": "Feels alone at night."}],
    }

    for text in (
        f"```json\n{json.dumps(payload)}\n```",
        f"Here is the summary:\n{json.dumps(payload)}\nLet me know if you need more.",
    ):
        genai.Client.return_value.models.generate_content_stream.return_value = iter([
            _Chunk(text)
        ])
        collection = MagicMock()

        data = module.generate("u1", ["nature"], ["alone"], collection)

        assert data == payload
        collection.update_one.assert_called_once_with(
            {"user_id": "u1"}, {"$set": {"data": payload}}, upsert=True
        )


@pytest.mark.parametrize(
    "bad_payload",
    [
        [],
        {"positive": []},
        {"positive": "not-a-list", "negative": []},
        {"positive": ["not-a-dict"], "negative": []},
        {"positive": [{"theme": "Hope"}], "negative": []},
        {"positive": [{"theme": "   ", "meaning": "valid"}], "negative": []},
        {"positive": [{"theme": "Hope", "meaning": 123}], "negative": []},
    ],
)
def test_generate_rejects_malformed_schema_without_writing_to_db(llms, bad_payload):
    module, genai = llms
    genai.Client.return_value.models.generate_content_stream.return_value = iter([
        _Chunk(json.dumps(bad_payload))
    ])
    collection = MagicMock()

    with pytest.raises(ValueError):
        module.generate("u1", ["hope"], ["stress"], collection)

    collection.update_one.assert_not_called()


def test_generate_rejects_invalid_json_without_writing_to_db(llms):
    module, genai = llms
    genai.Client.return_value.models.generate_content_stream.return_value = iter([
        _Chunk("not valid json at all")
    ])
    collection = MagicMock()

    with pytest.raises(ValueError, match="Invalid JSON from Gemini"):
        module.generate("u1", ["hope"], [], collection)

    collection.update_one.assert_not_called()

