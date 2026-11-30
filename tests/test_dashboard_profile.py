"""Tests for the dashboard profile page."""

USER_ID = '5f0000000000000000000001'


def _log_in(client, mock_mongo, participant_id=USER_ID):
    mock_mongo.users.find_one.return_value = {
        '_id': USER_ID,
        'username': 'alice',
        'email': 'alice@example.com',
        'password_hash': 'unused',
        'role': 'participant',
        'participant_id': participant_id,
    }
    with client.session_transaction() as session:
        session['_user_id'] = USER_ID


def test_profile_for_user_without_posts_returns_404(
    client, mock_mongo, monkeypatch
):
    monkeypatch.setattr('dreams_app.app.dashboard.main.plt', object())
    monkeypatch.setattr('dreams_app.app.dashboard.main.np', object())
    monkeypatch.setattr('dreams_app.app.dashboard.main.pd', object())
    _log_in(client, mock_mongo, participant_id='nobody')
    posts = mock_mongo.__getitem__.return_value
    posts.find.return_value.sort.return_value = []

    response = client.get('/dashboard/user/nobody')

    assert response.status_code == 404
    assert 'No posts found' in response.get_data(as_text=True)


def test_dashboard_index_lists_only_the_current_participant(client, mock_mongo):
    _log_in(client, mock_mongo, participant_id='alice')
    posts = mock_mongo.__getitem__.return_value
    posts.distinct.return_value = ['alice']

    response = client.get('/dashboard/')

    assert response.status_code == 200
    html = response.get_data(as_text=True)
    assert '/dashboard/user/alice/narrative' in html
    assert '/dashboard/user/bob/narrative' not in html
    posts.distinct.assert_called_once_with('user_id', {'user_id': 'alice'})
