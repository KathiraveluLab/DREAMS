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


def _profile_with_posts(client, mock_mongo, monkeypatch, posts_data):
    monkeypatch.setattr('dreams_app.app.dashboard.main.generate', None)
    monkeypatch.setattr('dreams_app.app.dashboard.main.generate_wordcloud_b64', lambda *args: '')
    _log_in(client, mock_mongo, participant_id='alice')
    collection = mock_mongo.__getitem__.return_value
    collection.find.return_value.sort.return_value = posts_data
    collection.find_one.return_value = None
    return client.get('/dashboard/user/alice')


def _post(day, **fields):
    from datetime import datetime
    return {'user_id': 'alice', 'timestamp': datetime(2026, 1, day), **fields}


def test_profile_links_to_review_before_latest_entry(client, mock_mongo, monkeypatch):
    response = _profile_with_posts(client, mock_mongo, monkeypatch, [
        _post(1, _id='5f0000000000000000000002', chime_analysis={'label': 'Hope'}),
        _post(2, _id='5f0000000000000000000003', corrected_label='Identity'),
    ])

    assert response.status_code == 200
    assert b'/dashboard/review_chime?before=5f0000000000000000000003' in response.data


def test_latest_feedback_uses_first_review_guard(client, mock_mongo, monkeypatch):
    response = _profile_with_posts(client, mock_mongo, monkeypatch, [
        _post(1, _id='5f0000000000000000000002', chime_analysis={'label': 'Hope'}),
    ])

    assert b'Accept Prediction' in response.data
    assert b'first_review: true' in response.data
    assert b'Review previous predictions' not in response.data


def test_profile_counts_posts_without_sentiment_as_neutral(client, mock_mongo, monkeypatch):
    response = _profile_with_posts(client, mock_mongo, monkeypatch, [
        _post(1, sentiment={'label': 'positive', 'score': 0.9}),
        _post(2),  # stored before sentiment analysis ran
        _post(3, sentiment=None),
        _post(4, sentiment={}),
        _post(5),  # the latest post, which the page shows in full
    ])

    assert response.status_code == 200
    assert 'Sentiment: neutral' in response.get_data(as_text=True)


def test_profile_renders_when_latest_post_has_none_chime_analysis(
    client, mock_mongo, monkeypatch
):
    import re

    response = _profile_with_posts(client, mock_mongo, monkeypatch, [
        _post(1, sentiment={'label': 'positive', 'score': 0.9}, chime_analysis=None),
    ])

    assert response.status_code == 200
    html = response.get_data(as_text=True)
    assert re.search(r'<span class="badge bg-info[^>]*>\s*None\s*</span>', html)


def test_profile_handles_mixed_naive_and_aware_timestamps(
    client, mock_mongo, monkeypatch
):
    from datetime import datetime, timedelta, timezone
    import dreams_app.app.dashboard.main as dashboard_main

    # Out of chronological order, with a +05:30 offset (10:00 UTC) whose wall
    # clock is ahead of the 11:00 UTC post, so UTC normalization flips their order.
    posts_data = [
        {
            'user_id': 'alice',
            'timestamp': datetime(
                2026, 1, 3, 15, 30, tzinfo=timezone(timedelta(hours=5, minutes=30))
            ),
            'sentiment': {'label': 'positive', 'score': 0.9},
        },
        {
            'user_id': 'alice',
            'timestamp': '2026-01-03T11:00:00+00:00',
            'sentiment': {'label': 'negative', 'score': 0.8},
        },
        {
            'user_id': 'alice',
            'timestamp': datetime(2026, 1, 2, 10, 0, tzinfo=timezone.utc),
            'sentiment': {'label': 'neutral', 'score': 0.7},
        },
        {
            'user_id': 'alice',
            'timestamp': '2026-01-01T10:00:00.123456',
            'sentiment': {'label': 'positive', 'score': 0.85},
        },
        {
            'user_id': 'alice',
            'timestamp': datetime(2026, 1, 1, 9, 0),
            'sentiment': {'label': 'positive', 'score': 0.92},
        },
    ]

    captured = {}
    original_dataframe = dashboard_main.pd.DataFrame

    def capture_dataframe(data, *args, **kwargs):
        df = original_dataframe(data, *args, **kwargs)
        captured['timestamps'] = list(df['timestamp'])
        return df

    monkeypatch.setattr(dashboard_main.pd, 'DataFrame', capture_dataframe)

    response = _profile_with_posts(client, mock_mongo, monkeypatch, posts_data)

    assert response.status_code == 200
    assert captured['timestamps'] == [
        datetime(2026, 1, 1, 9, 0),
        datetime(2026, 1, 1, 10, 0, 0, 123456),
        datetime(2026, 1, 2, 10, 0),
        datetime(2026, 1, 3, 10, 0),
        datetime(2026, 1, 3, 11, 0),
    ]
    html = response.get_data(as_text=True)
    assert 'Sentiment: negative' in html
    assert '2026-01-03 11:00' in html


def test_profile_ignores_non_string_chime_labels(client, mock_mongo, monkeypatch):
    response = _profile_with_posts(client, mock_mongo, monkeypatch, [
        _post(1, sentiment={'label': 'positive', 'score': 0.9}, corrected_label=['Hope']),
        _post(2, sentiment={'label': 'neutral', 'score': 0.7}, corrected_label={'label': 'Hope'}),
        _post(3, sentiment={'label': 'positive', 'score': 0.8}, corrected_label=123),
        _post(4, sentiment={'label': 'positive', 'score': 0.8}, chime_analysis={'label': ['Meaning']}),
        _post(5, sentiment={'label': 'positive', 'score': 0.9}, corrected_label='Hope'),
    ])

    assert response.status_code == 200
    assert 'Hope' in response.get_data(as_text=True)


def test_accept_button_is_only_shown_for_labels_that_can_be_saved(
    client, mock_mongo, monkeypatch
):
    for label, can_accept in [('Hope', True), ('Uncategorized', False)]:
        response = _profile_with_posts(client, mock_mongo, monkeypatch, [
            _post(1, chime_analysis={'label': label, 'score': 0.0}),
        ])

        assert response.status_code == 200
        html = response.get_data(as_text=True)
        assert ('Accept Prediction' in html) == can_accept
        assert 'Edit Prediction' in html
