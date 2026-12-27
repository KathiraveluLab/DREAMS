"""Word clouds on the dashboard profile."""

import base64
import re
from datetime import datetime

import pytest

from dreams_app.app.dashboard.main import generate_wordcloud_b64

WordCloud = pytest.importorskip('wordcloud').WordCloud

USER_ID = '507f1f77bcf86cd799439011'


def _log_in_as_alice(client, mock_mongo):
    mock_mongo.users.find_one.return_value = {
        '_id': USER_ID,
        'username': 'alice',
        'email': 'alice@example.com',
        'password_hash': 'unused',
        'role': 'participant',
        'participant_id': 'alice',
    }
    with client.session_transaction() as session:
        session['_user_id'] = USER_ID


@pytest.mark.parametrize('keywords', [
    [], None, ['2025'], ['our'], ['10:30'], ['a'], ['😀'],
    ['2025', 'our', '10:30', 'a', '😀'],
])
def test_no_usable_words(keywords):
    assert generate_wordcloud_b64(keywords, 'GnBu') is None


@pytest.mark.parametrize('keywords', [
    ['garden'], ['कमल'], ['2025', 'our', 'garden', '😀'],
])
def test_wordcloud_png(keywords):
    encoded = generate_wordcloud_b64(keywords, 'GnBu')
    assert base64.b64decode(encoded, validate=True).startswith(b'\x89PNG\r\n\x1a\n')


def test_drawing_error_propagates(monkeypatch):
    def fail(self, frequencies):
        raise ValueError('drawing failed')

    monkeypatch.setattr(WordCloud, 'generate_from_frequencies', fail)
    with pytest.raises(ValueError, match='drawing failed'):
        generate_wordcloud_b64(['garden'], 'GnBu')


@pytest.mark.parametrize('positive, negative', [
    (True, False), (False, True), (True, True), (False, False),
])
def test_profile_wordclouds(client, mock_mongo, monkeypatch, positive, negative):
    monkeypatch.setattr('dreams_app.app.dashboard.main.generate', None)
    _log_in_as_alice(client, mock_mongo)
    collection = mock_mongo.__getitem__.return_value
    collection.find.return_value.sort.return_value = [
        {'user_id': 'alice', 'timestamp': datetime(2026, 1, 1)},
    ]
    keywords = {
        'positive_keywords': [{'keyword': 'garden' if positive else '2025'}],
        'negative_keywords': [{'keyword': 'storm' if negative else 'our'}],
    }
    collection.find_one.side_effect = [keywords, None]  # keywords, then thematic analysis

    response = client.get('/dashboard/user/alice')

    assert response.status_code == 200
    html = response.get_data(as_text=True)
    images = re.findall(r'<img\b[^>]*>', html)
    assert any('alt="Positive Word Cloud"' in img for img in images) == positive
    assert any('alt="Negative Word Cloud"' in img for img in images) == negative
    assert html.count('Not enough words to show yet.') == 2 - positive - negative
    for img in images:
        src = re.search(r'src="([^"]*)"', img)
        assert src and src.group(1).split(',')[-1] not in ('', 'None')
