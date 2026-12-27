"""Themes on the dashboard are only requested when there are keywords."""

from datetime import datetime
from unittest.mock import MagicMock, patch

import pytest

USER_ID = '507f1f77bcf86cd799439011'
GENERATE = 'dreams_app.app.dashboard.main.generate'
NO_THEMES = 'No themes to show yet.'
NO_KEYWORDS = 'There are no keywords to find themes in yet.'
THEMES = {
    'positive': [{'theme': 'Growing things', 'meaning': 'The garden brings calm.'}],
    'negative': [{'theme': 'Rough weather', 'meaning': 'Storms feel heavy.'}],
}

WITHOUT_KEYWORDS = [
    None,
    {},
    {'positive_keywords': [], 'negative_keywords': []},
    {'positive_keywords': []},
    {'positive_keywords': [{'keyword': ''}], 'negative_keywords': [{'keyword': ' \t\n'}]},
    {'positive_keywords': [{'keyword': '\u00a0'}]},
]
WITH_KEYWORDS = [
    ({'positive_keywords': [{'keyword': 'garden'}]}, ['garden'], []),
    ({'negative_keywords': [{'keyword': 'storm'}], 'positive_keywords': []}, [], ['storm']),
    ({'positive_keywords': [{'keyword': ' '}], 'negative_keywords': [{'keyword': 'storm'}]},
     [' '], ['storm']),
    ({'positive_keywords': [{'keyword': 'garden'}], 'negative_keywords': [{'keyword': 'storm'}]},
     ['garden'], ['storm']),
]


@pytest.fixture
def collections(client, mock_mongo):
    """Log in as alice, who has one neutral post, with one fake per collection."""
    fakes = {name: MagicMock() for name in ('posts', 'keywords', 'thematic_analysis')}
    fakes['posts'].find.return_value.sort.side_effect = lambda *args: [
        {'user_id': 'alice', 'timestamp': datetime(2026, 1, 1), 'caption': 'A walk',
         'sentiment': {'label': 'neutral', 'score': 0.9}},
    ]
    fakes['keywords'].find_one.return_value = None
    fakes['thematic_analysis'].find_one.return_value = None
    mock_mongo.__getitem__.side_effect = fakes.__getitem__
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
    return fakes


def _open_profile(client):
    response = client.get('/dashboard/user/alice')
    assert response.status_code == 200
    return response.get_data(as_text=True)


@pytest.mark.parametrize('keywords', WITHOUT_KEYWORDS)
def test_profile_without_keywords_asks_for_no_themes(client, collections, keywords):
    collections['keywords'].find_one.return_value = keywords

    with patch(GENERATE, return_value=THEMES) as generate:
        html = _open_profile(client)

    generate.assert_not_called()
    collections['thematic_analysis'].update_one.assert_not_called()
    assert html.count(NO_THEMES) == 2


@pytest.mark.parametrize('keywords, positive, negative', WITH_KEYWORDS)
def test_profile_with_keywords_asks_for_themes(client, collections, keywords, positive, negative):
    collections['keywords'].find_one.return_value = keywords

    with patch(GENERATE, return_value=THEMES) as generate:
        html = _open_profile(client)

    generate.assert_called_once_with(
        'alice', positive, negative, collections['thematic_analysis'])
    assert 'Growing things' in html and 'Rough weather' in html
    assert NO_THEMES not in html


def test_first_keyword_brings_the_first_themes(client, collections):
    with patch(GENERATE, return_value=THEMES) as generate:
        assert 'Growing things' not in _open_profile(client)
        collections['keywords'].find_one.return_value = {
            'positive_keywords': [{'keyword': 'garden'}], 'negative_keywords': [],
        }
        assert 'Growing things' in _open_profile(client)

    generate.assert_called_once()


def test_saved_themes_are_still_shown(client, collections):
    collections['thematic_analysis'].find_one.return_value = {'user_id': 'alice', 'data': THEMES}

    with patch(GENERATE) as generate:
        html = _open_profile(client)

    generate.assert_not_called()
    assert 'Growing things' in html and 'Rough weather' in html


def test_only_the_empty_side_says_there_are_no_themes(client, collections):
    collections['thematic_analysis'].find_one.return_value = {
        'user_id': 'alice', 'data': {'positive': THEMES['positive'], 'negative': []},
    }

    html = _open_profile(client)

    assert 'Growing things' in html
    assert html.count(NO_THEMES) == 1


@pytest.mark.parametrize('keywords', WITHOUT_KEYWORDS)
def test_refresh_without_keywords_asks_for_no_themes(client, collections, keywords):
    collections['keywords'].find_one.return_value = keywords

    with patch(GENERATE, return_value=THEMES) as generate:
        response = client.post('/dashboard/refresh_thematic/alice')

    generate.assert_not_called()
    assert collections['thematic_analysis'].mock_calls == []
    assert response.status_code == 400
    # The page's script shows `message` when `success` is false.
    assert response.get_json() == {
        'success': False, 'error': NO_KEYWORDS, 'message': NO_KEYWORDS}


@pytest.mark.parametrize('keywords, positive, negative', WITH_KEYWORDS)
def test_refresh_with_keywords_asks_for_themes(client, collections, keywords, positive, negative):
    collections['keywords'].find_one.return_value = keywords

    with patch(GENERATE, return_value=THEMES) as generate:
        response = client.post('/dashboard/refresh_thematic/alice')

    generate.assert_called_once_with(
        'alice', positive, negative, collections['thematic_analysis'])
    assert response.status_code == 200
    assert response.get_json()['thematic_data'] == THEMES
