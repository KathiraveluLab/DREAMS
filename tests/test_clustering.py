"""Tests for keyword clustering (dreams_app/core/extra/clustering.py)."""

from unittest.mock import MagicMock

import numpy as np
import pytest

from dreams_app.core.extra import clustering

# Keywords as upload_post stores them in Mongo: the embedding is removed before saving.
POSITIVE = ['park', 'friend', 'garden', 'walk']
NEGATIVE = ['hospital', 'night', 'alone', 'pain']


def _stored(words):
    return [{'keyword': w, 'timestamp': '2026-10-18T10:00:00'} for w in words]


def _doc():
    return {
        'user_id': 'alice',
        'positive_keywords': _stored(POSITIVE),
        'negative_keywords': _stored(NEGATIVE),
    }


def _fake_embed(keywords):
    """Two well-separated groups: the positive words and the negative words."""
    rng = np.random.default_rng(0)
    base = {w: [1.0, 0.0, 0.0] for w in POSITIVE}
    base.update({w: [0.0, 1.0, 0.0] for w in NEGATIVE})
    return np.array([np.array(base[k]) + rng.normal(0, 0.1, 3) for k in keywords])


def test_stored_embeddings_are_used_when_present():
    doc = {'positive_keywords': [{'keyword': 'park', 'embedding': [0.1, 0.2]}]}

    vectors, metadata = clustering.get_vectors_and_metadata(doc)

    assert vectors.tolist() == [[0.1, 0.2]]
    assert metadata == [{'keyword': 'park', 'sentiment': 'positive_keywords'}]


def test_keywords_without_stored_embedding_are_embedded_on_demand():
    vectors, metadata = clustering.get_vectors_and_metadata(_doc(), embed=_fake_embed)

    assert vectors.shape == (8, 3)
    assert [m['keyword'] for m in metadata] == POSITIVE + NEGATIVE
    assert {m['sentiment'] for m in metadata} == {'positive_keywords', 'negative_keywords'}


def test_keywords_without_embedding_give_no_vectors_when_nothing_can_embed():
    vectors, metadata = clustering.get_vectors_and_metadata(_doc())

    assert len(vectors) == 0
    assert metadata == []


def test_clustering_runs_for_keywords_stored_without_embeddings(monkeypatch):
    pytest.importorskip('hdbscan')
    monkeypatch.setattr(clustering, '_embed_keywords', _fake_embed)
    collection = MagicMock()
    collection.find.return_value = [_doc()]

    clustering.cluster_keywords_for_all_users(collection)

    collection.update_one.assert_called_once()
    query, update = collection.update_one.call_args[0]
    assert query == {'user_id': 'alice'}
    result = update['$set']['clustered_keywords']
    assert {r['keyword'] for r in result} == set(POSITIVE + NEGATIVE)
    labels = {r['keyword']: r['cluster'] for r in result}
    assert len({labels[w] for w in POSITIVE}) == 1
    assert len({labels[w] for w in NEGATIVE}) == 1
    assert labels['park'] != labels['hospital']


def test_user_is_skipped_when_keywords_cannot_be_embedded(monkeypatch):
    pytest.importorskip('hdbscan')
    monkeypatch.setattr(clustering, '_embed_keywords', lambda keywords: None)
    collection = MagicMock()
    collection.find.return_value = [_doc()]

    clustering.cluster_keywords_for_all_users(collection)

    collection.update_one.assert_not_called()


def test_keyword_extraction_strips_blip_artifacts_before_parsing(monkeypatch):
    from dreams_app.core.extra import keywords

    seen = []

    def fake_nlp(text):
        seen.append(text)
        return MagicMock(ents=[], noun_chunks=[], __iter__=lambda self: iter([]))

    monkeypatch.setattr(keywords, '_get_nlp', lambda: fake_nlp)
    monkeypatch.setattr(keywords, '_get_keyword_model', lambda: MagicMock())

    keywords.extract_keywords_and_vectors('Arafed man standing in front of a church')
    assert seen == ['man standing in front of a church']

    seen.clear()
    keywords.extract_keywords_and_vectors('arafed, a woman sitting on a bench')
    assert seen == ['a woman sitting on a bench']

    seen.clear()
    assert keywords.extract_keywords_and_vectors('arafed araflane') == []
    assert seen == []


def test_stored_numpy_array_embeddings_are_accepted():
    doc = {
        'positive_keywords': [
            {'keyword': 'park', 'embedding': np.array([0.1, 0.2, 0.3])},
            {'keyword': 'walk', 'embedding': np.array([0.4, 0.5, 0.6])},
        ]
    }

    vectors, metadata = clustering.get_vectors_and_metadata(doc)

    assert vectors.shape == (2, 3)
    assert [m['keyword'] for m in metadata] == ['park', 'walk']


def test_malformed_keyword_entries_and_invalid_embeddings_are_skipped():
    seen = []

    def tracking_embed(words):
        seen.extend(words)
        return np.ones((len(words), 2), dtype=float)

    doc = {
        'positive_keywords': [
            None,
            'not-a-dict',
            {'keyword': 123, 'embedding': None},
            {'keyword': '   ', 'embedding': []},
            {'keyword': 'bad-str-vec', 'embedding': 'not-a-vector'},
            {'keyword': 'nan-vec', 'embedding': [float('nan'), 1.0]},
            {'keyword': 'valid-stored', 'embedding': [0.5, 0.5]},
            {'keyword': 'needs-embed'},
        ],
        'negative_keywords': None,
    }

    vectors, metadata = clustering.get_vectors_and_metadata(doc, embed=tracking_embed)

    assert seen == ['bad-str-vec', 'nan-vec', 'needs-embed']
    assert vectors.shape == (4, 2)
    assert [m['keyword'] for m in metadata] == [
        'valid-stored',
        'bad-str-vec',
        'nan-vec',
        'needs-embed',
    ]


def test_non_dict_document_returns_empty_vectors():
    vectors, metadata = clustering.get_vectors_and_metadata(None)

    assert len(vectors) == 0
    assert metadata == []


def test_batch_clustering_continues_when_one_user_extraction_fails(monkeypatch):
    pytest.importorskip('hdbscan')
    monkeypatch.setattr(clustering, '_embed_keywords', _fake_embed)

    bad_doc = {
        'user_id': 'broken-user',
        'positive_keywords': [
            {'keyword': 'a', 'embedding': [1.0, 2.0]},
            {'keyword': 'b', 'embedding': [1.0, 2.0, 3.0]},  # mismatched dimensions
        ],
    }
    good_doc = _doc()

    collection = MagicMock()
    collection.find.return_value = ['not-a-doc', bad_doc, good_doc]

    clustering.cluster_keywords_for_all_users(collection)

    collection.update_one.assert_called_once()
    query, _ = collection.update_one.call_args[0]
    assert query == {'user_id': 'alice'}

