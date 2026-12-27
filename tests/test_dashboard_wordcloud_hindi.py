"""Hindi words in the dashboard word clouds are shown as page text."""

import re
from datetime import datetime

import pytest

from dreams_app.app.dashboard.main import hindi_word_cloud

pytest.importorskip('wordcloud')

USER_ID = '507f1f77bcf86cd799439011'


def _words(keywords):
    return {word['text'] for word in hindi_word_cloud(keywords, 'GnBu')}


@pytest.mark.parametrize('keywords, expected', [
    (['कमल'], {'कमल'}),
    (['कमल happy 😊'], {'कमल', 'happy'}),
    (['कमल', 'Garden', '2025', 'our'], {'कमल', 'Garden'}),
    # Vowel signs, joined letters, a nukta, and explicit joiners stay inside the word.
    (['क्षत्रिय', 'हिन्दी', 'कि', 'ज़िंदगी', 'दुःख', 'माँ'],
     {'क्षत्रिय', 'हिन्दी', 'कि', 'ज़िंदगी', 'दुःख', 'माँ'}),
    (['क्\u200dष', 'क्\u200cष'], {'क्\u200dष', 'क्\u200cष'}),
    # WordCloud keeps single letters too.
    (['घर', 'X', 'ॐ'], {'घर', 'X', 'ॐ'}),
    # The Hindi full stop is not part of a word.
    (['घर। स्कूल॥'], {'घर', 'स्कूल'}),
    # Too long for a WordCloud picture.
    (['क' * 1000, 'कमल'], {'क' * 1000, 'कमल'}),
])
def test_hindi_words_stay_whole(keywords, expected):
    assert _words(keywords) == expected


@pytest.mark.parametrize('keywords', [
    [], ['garden'], ['ŋaġik', 'café'], ['😊'], ['२०२५'], ['।'], ['\u093f'],
    ['garden', '२०२५', '।'],  # these signs are never drawn, so keep the image
])
def test_no_hindi_words(keywords):
    assert hindi_word_cloud(keywords, 'GnBu') == []


def test_common_words_come_first_and_are_larger():
    words = hindi_word_cloud(['घर', 'कमल', 'कमल', 'बारिश', 'कमल', 'बारिश'], 'GnBu')

    assert [word['text'] for word in words] == ['कमल', 'बारिश', 'घर']
    assert [word['size'] for word in words] == [2.2, 1.8, 1.4]
    assert all(re.fullmatch('#[0-9a-f]{6}', word['color']) for word in words)


def test_number_of_words_is_limited():
    letters = 'कखगघचछजझटठडढतथदध'

    assert len(hindi_word_cloud([a + b for a in letters for b in letters], 'GnBu')) == 50


def test_without_wordcloud_installed(monkeypatch):
    monkeypatch.setattr('dreams_app.app.dashboard.main.WordCloud', None)

    assert hindi_word_cloud(['कमल'], 'GnBu') == []


def _open_profile(client, mock_mongo, monkeypatch, positive, negative):
    monkeypatch.setattr('dreams_app.app.dashboard.main.generate', None)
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
    collection = mock_mongo.__getitem__.return_value
    collection.find.return_value.sort.return_value = [
        {'user_id': 'alice', 'timestamp': datetime(2026, 1, 1)},
    ]
    keywords = {
        'positive_keywords': [{'keyword': keyword} for keyword in positive],
        'negative_keywords': [{'keyword': keyword} for keyword in negative],
    }
    collection.find_one.side_effect = [keywords, None]  # keywords, then thematic analysis

    response = client.get('/dashboard/user/alice')

    assert response.status_code == 200
    return response.get_data(as_text=True)


@pytest.mark.parametrize('hindi_is_positive', [True, False])
def test_profile_shows_hindi_as_text_and_english_as_image(
        client, mock_mongo, monkeypatch, hindi_is_positive):
    sides = [['क्षत्रिय happy 😊'], ['storm']]
    html = _open_profile(
        client, mock_mongo, monkeypatch, *(sides if hindi_is_positive else sides[::-1]))

    shown = re.findall(r'<span style="font-size: [\d.]+rem; color: #\w{6};">([^<]*)</span>', html)
    assert set(shown) == {'क्षत्रिय', 'happy'}
    assert ('alt="Positive Word Cloud"' in html) != hindi_is_positive
    assert ('alt="Negative Word Cloud"' in html) == hindi_is_positive
    assert 'Not enough words to show yet.' not in html


def test_profile_with_only_hindi_numbers(client, mock_mongo, monkeypatch):
    html = _open_profile(client, mock_mongo, monkeypatch, ['२०२५'], [])

    assert html.count('Not enough words to show yet.') == 2
