"""Word clouds on the dashboard profile show keywords in every script."""

import html
import re
from datetime import datetime
from types import SimpleNamespace

import pytest

from dreams_app.app.dashboard import main as dashboard

WordCloud = pytest.importorskip('wordcloud').WordCloud

USER_ID = '507f1f77bcf86cd799439011'
# Words with letters that WordCloud's font lacks, or that WordCloud cuts into pieces.
NOT_IN_IMAGE = {
    'Amharic': 'የአትክልት ቦታ',
    'Arabic': 'حديقتي جميلة',
    'Bengali': 'আমার বাগান',
    'Cherokee': 'ᏣᎳᎩ',
    'Chinese': '我的花园很漂亮',
    'Chinese outside the BMP': '𠮷野家',
    'Digit with a sign': '१_',
    'Gujarati': 'મારો બગીચો',
    'Hebrew': 'הגינה שלי',
    'German with a joiner': 'Auf\u200clage',
    'Hindi': 'क्षत्रिय हिन्दी',
    'Inuktitut': 'ᐃᓄᒃᑎᑐᑦ',
    'Japanese': '私の庭は美しい',
    'Korean': '아름다운 정원',
    'Persian with a joiner': 'می\u200cخواهم',
    'Roman numeral': 'ⅳ',
    'Tamil': 'என் தோட்டம்',
    'Thai': 'สวนของฉันสวยมาก',
    'Tlingit with a combining line': 'x\u0331óot',
    'With an enclosing mark': 'sun\u20ddrise',
}
IN_IMAGE = {
    'English': 'garden',
    'Greek': 'κήπος',
    'Iñupiaq': 'ŋaġik',
    'Russian': 'красивый',
    'Vietnamese': 'vườn',
}


def _texts(keywords):
    return [word['text'] for word in dashboard.text_word_cloud(keywords, 'GnBu')]


def _open_profile(client, mock_mongo, monkeypatch, positive, negative):
    """Return the page text and the word spans on it."""
    monkeypatch.setattr(dashboard, 'generate', None)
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
    page = response.get_data(as_text=True)
    return page, re.findall(r'<span dir="auto" style="[^"]*">([^<]*)</span>', page)


@pytest.mark.parametrize('keyword', NOT_IN_IMAGE.values(), ids=NOT_IN_IMAGE)
def test_profile_shows_the_whole_keyword_as_text(client, mock_mongo, monkeypatch, keyword):
    page, words = _open_profile(client, mock_mongo, monkeypatch, [keyword, 'happy 😊'], ['storm'])

    assert words == [keyword, 'happy 😊']
    assert 'alt="Positive Word Cloud"' not in page
    assert 'alt="Negative Word Cloud"' in page
    assert 'Not enough words to show yet.' not in page


@pytest.mark.parametrize('keyword', IN_IMAGE.values(), ids=IN_IMAGE)
def test_profile_keeps_the_image_when_the_font_has_the_letters(
        client, mock_mongo, monkeypatch, keyword):
    page, words = _open_profile(client, mock_mongo, monkeypatch, ['storm'], [keyword])

    assert words == []
    assert 'alt="Positive Word Cloud"' in page
    assert 'alt="Negative Word Cloud"' in page


@pytest.mark.parametrize('letters, shown_as_text', [
    ('garden', False), ('gard', True), ('花园', True), ('garden花园', False),
])
def test_the_font_decides_and_not_a_list_of_scripts(monkeypatch, letters, shown_as_text):
    font = SimpleNamespace(get_charmap=lambda: {ord(letter): 1 for letter in letters})
    monkeypatch.setattr(dashboard, 'get_font', lambda path: font)
    keywords = ['garden', '花园'] if '花' in letters else ['garden']

    assert _texts(keywords) == (keywords if shown_as_text else [])


def test_image_keeps_accents_that_are_stored_separately(monkeypatch):
    drawn = []
    draw = WordCloud.generate_from_frequencies

    def spy(self, frequencies):
        drawn.extend(frequencies)
        return draw(self, frequencies)

    monkeypatch.setattr(WordCloud, 'generate_from_frequencies', spy)

    assert _texts(['cafe\u0301']) == []
    assert dashboard.generate_wordcloud_b64(['cafe\u0301'], 'GnBu')
    assert drawn == ['caf\u00e9']


@pytest.mark.parametrize('keywords', [
    [], [''], [' \t'], ['2025'], ['२०२५'], ['।'], ['。'], ['😊'], ['\u093f'],
    # The image leaves these signs out, so they are no reason to give it up.
    ['garden', '२०२५', '。', '😊'], ['garden २'], ['love ❤️ day 1️⃣'],
])
def test_nothing_the_image_would_miss(keywords):
    assert _texts(keywords) == []


def test_numbers_and_emoji_alone_are_left_out():
    assert _texts(['花园', '2025', '२०२५', '😊', '。', ' ']) == ['花园']


def test_same_keyword_is_counted_once_however_it_is_stored():
    words = dashboard.text_word_cloud(
        ['花园', '\u1112\u1161\u11ab', '한', 'my  garden', 'my garden', 'my garden '], 'GnBu')

    assert [word['text'] for word in words] == ['my garden', '한', '花园']
    assert [word['size'] for word in words] == [2.2, 1.8, 1.4]
    assert all(re.fullmatch('#[0-9a-f]{6}', word['color']) for word in words)


def test_number_of_keywords_is_limited():
    assert len(_texts([f'花园{i}' for i in range(60)])) == 50


def test_without_wordcloud_installed(monkeypatch):
    monkeypatch.setattr(dashboard, 'WordCloud', None)

    assert _texts(['花园']) == []


def test_hostile_keyword_is_shown_as_plain_text(client, mock_mongo, monkeypatch):
    hostile = '花园"><script>alert(1)</script><img src=x onerror=\'alert(1)\'>'

    page, words = _open_profile(client, mock_mongo, monkeypatch, [hostile], [])

    assert [html.unescape(word) for word in words] == [hostile]
    assert '<script>alert(1)' not in page and '<img src=x' not in page
