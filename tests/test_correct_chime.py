"""Tests for POST /dashboard/correct_chime."""

import datetime
from unittest.mock import MagicMock, patch

import pytest
from bson.objectid import ObjectId

from dreams_app.app.dashboard.main import MAX_CORRECTIONS_PER_HOUR

USER_ID = '5f0000000000000000000001'
POST_ID = '5f0000000000000000000002'
FL_TRIGGER = 'dreams_app.app.dashboard.main._maybe_trigger_fl_training'


def _log_in(client, mock_mongo):
    mock_mongo.users.find_one.return_value = {
        '_id': USER_ID,
        'username': 'alice',
        'email': 'alice@example.com',
        'password_hash': 'unused',
    }
    with client.session_transaction() as session:
        session['_user_id'] = USER_ID


def _posts(mock_mongo):
    """The mocked 'posts' collection used by the route."""
    posts = mock_mongo.__getitem__.return_value
    posts.aggregate.return_value = []
    return posts


def _correct(client, **overrides):
    payload = {'post_id': POST_ID, 'corrected_label': 'Hope'}
    payload.update(overrides)
    return client.post('/dashboard/correct_chime', json=payload)


def test_correct_chime_requires_login(client):
    response = _correct(client)

    assert response.status_code == 302
    assert '/auth/login' in response.headers['Location']


def test_correct_chime_rejects_missing_fields(client, mock_mongo):
    _log_in(client, mock_mongo)

    response = client.post('/dashboard/correct_chime', json={'post_id': POST_ID})

    assert response.status_code == 400
    assert response.get_json()['error'] == 'Missing fields'


def test_correct_chime_rejects_invalid_post_id(client, mock_mongo):
    _log_in(client, mock_mongo)

    response = _correct(client, post_id='not-an-object-id')

    assert response.status_code == 400
    assert response.get_json()['error'] == 'Invalid post ID format'


def test_correct_chime_rejects_unknown_label(client, mock_mongo):
    _log_in(client, mock_mongo)

    response = _correct(client, corrected_label='Happiness')

    assert response.status_code == 400
    assert response.get_json()['error'] == 'Invalid label value'


@pytest.mark.parametrize('body', ['null', '[]', '"text"'])
def test_correct_chime_rejects_non_object_body(client, mock_mongo, body):
    _log_in(client, mock_mongo)

    response = client.post(
        '/dashboard/correct_chime', data=body, content_type='application/json'
    )

    assert response.status_code == 400
    assert response.get_json()['error'] == 'Invalid request body'


@pytest.mark.parametrize('label', [['Hope'], {'a': 1}])
def test_correct_chime_rejects_non_string_label(client, mock_mongo, label):
    _log_in(client, mock_mongo)

    response = _correct(client, corrected_label=label)

    assert response.status_code == 400
    assert response.get_json()['error'] == 'Invalid label value'


def test_correct_chime_rate_limit(client, mock_mongo):
    _log_in(client, mock_mongo)
    posts = _posts(mock_mongo)
    posts.aggregate.return_value = [{'n': MAX_CORRECTIONS_PER_HOUR}]

    response = _correct(client)

    assert response.status_code == 429
    posts.update_one.assert_not_called()


def test_correct_chime_saves_correction_for_own_post(client, mock_mongo):
    _log_in(client, mock_mongo)
    posts = _posts(mock_mongo)
    posts.update_one.return_value = MagicMock(modified_count=1)

    with patch(FL_TRIGGER) as trigger:
        response = _correct(client)

    assert response.status_code == 200
    assert response.get_json() == {'success': True}

    posts.update_one.assert_called_once()
    query, update = posts.update_one.call_args[0]
    # The update is limited to the logged-in user's own post.
    assert query == {'_id': ObjectId(POST_ID), 'user_id': USER_ID}
    assert update['$set']['corrected_label'] == 'Hope'
    assert update['$set']['is_fl_processed'] is False
    assert update['$push']['correction_history']['label'] == 'Hope'
    trigger.assert_called_once()


def test_correct_chime_returns_404_when_nothing_changed(client, mock_mongo):
    _log_in(client, mock_mongo)
    posts = _posts(mock_mongo)
    posts.update_one.return_value = MagicMock(modified_count=0)

    with patch(FL_TRIGGER) as trigger:
        response = _correct(client)

    assert response.status_code == 404
    trigger.assert_not_called()


# The tests below use mongomock so the real rate-limit query runs.


def _real_db_log_in(app, client):
    import mongomock

    app.mongo = mongomock.MongoClient().db
    user_id = str(
        app.mongo.users.insert_one(
            {'username': 'alice', 'email': 'a@example.com', 'password_hash': 'x'}
        ).inserted_id
    )
    with client.session_transaction() as session:
        session['_user_id'] = user_id
    return user_id


def _new_post(app, user_id):
    return str(app.mongo.posts.insert_one({'user_id': user_id}).inserted_id)


def test_correct_chime_rate_limit_counts_repeated_corrections(app, client):
    user_id = _real_db_log_in(app, client)
    post_id = _new_post(app, user_id)

    with patch(FL_TRIGGER):
        codes = [
            _correct(client, post_id=post_id).status_code
            for _ in range(MAX_CORRECTIONS_PER_HOUR + 1)
        ]

    assert codes[:-1] == [200] * MAX_CORRECTIONS_PER_HOUR
    assert codes[-1] == 429


def test_correct_chime_rate_limit_counts_across_posts(app, client):
    user_id = _real_db_log_in(app, client)

    with patch(FL_TRIGGER):
        codes = [
            _correct(client, post_id=_new_post(app, user_id)).status_code
            for _ in range(MAX_CORRECTIONS_PER_HOUR + 1)
        ]

    assert codes[-1] == 429


def test_correct_chime_rate_limit_ignores_old_and_other_users_corrections(app, client):
    user_id = _real_db_log_in(app, client)
    old = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(hours=2)
    app.mongo.posts.insert_one({
        'user_id': user_id,
        'correction_history': [
            {'label': 'Hope', 'timestamp': old, 'user_id': user_id}
        ] * MAX_CORRECTIONS_PER_HOUR,
    })
    recent = datetime.datetime.now(datetime.timezone.utc)
    app.mongo.posts.insert_one({
        'user_id': 'someone-else',
        'correction_history': [
            {'label': 'Hope', 'timestamp': recent, 'user_id': 'someone-else'}
        ] * MAX_CORRECTIONS_PER_HOUR,
    })

    with patch(FL_TRIGGER):
        response = _correct(client, post_id=_new_post(app, user_id))

    assert response.status_code == 200


def _corrections(user_id, minutes_ago, count):
    when = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(minutes=minutes_ago)
    return [{'label': 'Hope', 'timestamp': when, 'user_id': user_id}] * count


@pytest.mark.parametrize('minutes_ago, expected', [(59, 429), (61, 200)])
def test_correct_chime_rate_limit_one_hour_window(app, client, minutes_ago, expected):
    user_id = _real_db_log_in(app, client)
    app.mongo.posts.insert_one({
        'user_id': user_id,
        'correction_history': _corrections(user_id, minutes_ago, MAX_CORRECTIONS_PER_HOUR),
    })

    with patch(FL_TRIGGER):
        response = _correct(client, post_id=_new_post(app, user_id))

    assert response.status_code == expected


def test_correct_chime_rate_limit_ignores_old_entries_in_recent_post(app, client):
    user_id = _real_db_log_in(app, client)
    app.mongo.posts.insert_one({
        'user_id': user_id,
        'correction_history': (
            _corrections(user_id, 61, MAX_CORRECTIONS_PER_HOUR) + _corrections(user_id, 1, 1)
        ),
    })

    with patch(FL_TRIGGER):
        response = _correct(client, post_id=_new_post(app, user_id))

    assert response.status_code == 200


def _real_db_log_in_mapped(app, client, participant_id):
    import mongomock

    app.mongo = mongomock.MongoClient().db
    account_id = str(
        app.mongo.users.insert_one({
            'username': 'alice',
            'email': 'a@example.com',
            'password_hash': 'x',
            'role': 'participant',
            'participant_id': participant_id,
        }).inserted_id
    )
    with client.session_transaction() as session:
        session['_user_id'] = account_id
    return account_id


def test_correct_chime_updates_post_of_mapped_participant(app, client):
    account_id = _real_db_log_in_mapped(app, client, 'p-001')
    post_id = _new_post(app, 'p-001')

    with patch(FL_TRIGGER):
        response = _correct(client, post_id=post_id)

    assert response.status_code == 200
    post = app.mongo.posts.find_one({'_id': ObjectId(post_id)})
    assert post['corrected_label'] == 'Hope'
    # The audit trail records the account that made the correction.
    assert post['correction_history'][0]['user_id'] == account_id


def test_correct_chime_rate_limit_counts_mapped_participant_posts(app, client):
    _real_db_log_in_mapped(app, client, 'p-001')
    app.mongo.posts.insert_one({
        'user_id': 'p-001',
        'correction_history': _corrections('p-001', 5, MAX_CORRECTIONS_PER_HOUR),
    })

    with patch(FL_TRIGGER):
        response = _correct(client, post_id=_new_post(app, 'p-001'))

    assert response.status_code == 429


@pytest.mark.parametrize('role', ['provider', 'admin'])
def test_correct_chime_rejects_non_participant_roles(app, client, role):
    import mongomock

    app.mongo = mongomock.MongoClient().db
    staff_id = str(
        app.mongo.users.insert_one({
            'username': 'staff',
            'email': 'staff@example.com',
            'password_hash': 'x',
            'role': role,
        }).inserted_id
    )
    with client.session_transaction() as session:
        session['_user_id'] = staff_id
    post_id = _new_post(app, 'p-001')

    with patch(FL_TRIGGER) as trigger:
        response = _correct(client, post_id=post_id)

    assert response.status_code == 403
    post = app.mongo.posts.find_one({'_id': ObjectId(post_id)})
    assert 'corrected_label' not in post
    assert 'correction_history' not in post
    trigger.assert_not_called()


def test_review_older_predictions_in_order(app, client):
    _real_db_log_in_mapped(app, client, 'p-001')
    posts = app.mongo.posts

    def entry(caption, day, label='Hope', **fields):
        return posts.insert_one({
            'user_id': 'p-001', 'caption': caption,
            'timestamp': datetime.datetime(2026, 1, day),
            'chime_analysis': {'label': label}, **fields,
        }).inserted_id

    oldest = entry('First entry', 1)
    older = entry('Second entry', 1)
    entry('Already reviewed', 2, corrected_label='None')
    entry('Unavailable', 3, label='Uncategorized')
    entry('   ', 4)
    entry('Missing analysis', 4, chime_analysis=None)
    latest = entry('Latest entry', 5)
    foreign = posts.insert_one({
        'user_id': 'p-002', 'timestamp': datetime.datetime(2026, 1, 4),
        'caption': 'Other participant', 'chime_analysis': {'label': 'Hope'},
    }).inserted_id

    def review(before):
        return client.get('/dashboard/review_chime', query_string={'before': str(before)})

    assert review(foreign).status_code == 404
    assert review('bad-id').status_code == 404
    assert review(ObjectId()).status_code == 404
    page = review(latest)
    assert page.status_code == 200
    assert b'Second entry' in page.data
    assert f'?before={older}' in page.get_data(as_text=True)
    assert b'First entry' not in page.data
    assert b'Other participant' not in page.data
    assert b'First entry' in review(older).data
    assert b'No earlier predictions' in review(oldest).data
    assert 'corrected_label' not in posts.find_one({'_id': older})

    with patch(FL_TRIGGER) as trigger:
        assert _correct(client, post_id=str(older), first_review=True).status_code == 200
        stale = _correct(client, post_id=str(older), first_review=True, corrected_label='Meaning')
        assert stale.status_code == 409
        trigger.assert_called_once()
    saved = posts.find_one({'_id': older})
    assert saved['corrected_label'] == 'Hope'
    assert len(saved['correction_history']) == 1
    assert saved['is_fl_processed'] is False
    assert b'First entry' in review(latest).data


@pytest.mark.parametrize('role', ['admin', 'provider'])
def test_review_is_participant_only(client, mock_mongo, role):
    _log_in(client, mock_mongo)
    mock_mongo.users.find_one.return_value['role'] = role
    assert client.get(f'/dashboard/review_chime?before={POST_ID}').status_code == 403


def test_first_review_cannot_change_another_participants_post(app, client):
    _real_db_log_in_mapped(app, client, 'p-001')
    post_id = _new_post(app, 'p-002')
    original = app.mongo.posts.find_one({'_id': ObjectId(post_id)})

    with patch(FL_TRIGGER) as trigger:
        response = _correct(client, post_id=post_id, first_review=True)

    assert response.status_code == 409
    assert app.mongo.posts.find_one({'_id': ObjectId(post_id)}) == original
    trigger.assert_not_called()


def test_review_requires_login(client):
    response = client.get(f'/dashboard/review_chime?before={POST_ID}')
    assert response.status_code == 302
    assert '/auth/login' in response.headers['Location']


def test_invalid_first_review_flag_does_not_replace_feedback(app, client):
    _real_db_log_in_mapped(app, client, 'p-001')
    post_id = app.mongo.posts.insert_one({
        'user_id': 'p-001', 'corrected_label': 'Meaning',
    }).inserted_id

    with patch(FL_TRIGGER) as trigger:
        response = _correct(client, post_id=str(post_id), first_review='true')
        trigger.assert_not_called()
    assert response.status_code == 400
    assert app.mongo.posts.find_one({'_id': post_id})['corrected_label'] == 'Meaning'
