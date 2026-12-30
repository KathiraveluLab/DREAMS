"""Tests for the authentication routes in dreams_app/app/auth.py."""

from werkzeug.security import check_password_hash, generate_password_hash


def _flashed_messages(client):
    """Return the flash messages currently stored in the client's session."""
    with client.session_transaction() as session:
        return [message for _, message in session.get('_flashes', [])]


def _register_form(**overrides):
    form = {
        'username': 'alice',
        'email': 'alice@example.com',
        'password': 'correct-horse',
    }
    form.update(overrides)
    return form


# --- /auth/register ---------------------------------------------------------

def test_register_with_missing_fields_redirects_back(client, mock_mongo):
    # The password is left out on purpose.
    response = client.post(
        '/auth/register',
        data={'username': 'alice', 'email': 'alice@example.com'},
    )

    assert response.status_code == 302
    assert response.headers['Location'].endswith('/auth/register')
    assert 'Please fill in all fields.' in _flashed_messages(client)
    mock_mongo.users.insert_one.assert_not_called()


def test_register_with_existing_username_is_rejected(client, mock_mongo):
    # The first lookup (by username) finds an existing user.
    mock_mongo.users.find_one.return_value = {'username': 'alice'}

    response = client.post('/auth/register', data=_register_form())

    assert response.status_code == 302
    assert response.headers['Location'].endswith('/auth/register')
    assert 'Please use a different username.' in _flashed_messages(client)
    mock_mongo.users.insert_one.assert_not_called()


def test_register_with_existing_email_is_rejected(client, mock_mongo):
    # Username lookup finds nobody, email lookup finds an existing user.
    mock_mongo.users.find_one.side_effect = [None, {'email': 'alice@example.com'}]

    response = client.post('/auth/register', data=_register_form())

    assert response.status_code == 302
    assert response.headers['Location'].endswith('/auth/register')
    assert 'Please use a different email address.' in _flashed_messages(client)
    mock_mongo.users.insert_one.assert_not_called()


def test_register_success_stores_hashed_password(client, mock_mongo):
    mock_mongo.users.find_one.return_value = None

    response = client.post('/auth/register', data=_register_form())

    assert response.status_code == 302
    assert response.headers['Location'].endswith('/auth/login')

    mock_mongo.users.insert_one.assert_called_once()
    stored = mock_mongo.users.insert_one.call_args[0][0]
    assert stored['username'] == 'alice'
    assert stored['email'] == 'alice@example.com'
    # The plain password must never be stored.
    assert stored['password_hash'] != 'correct-horse'
    assert check_password_hash(stored['password_hash'], 'correct-horse')


# --- /auth/login ------------------------------------------------------------

def test_login_with_unknown_username_is_rejected(client, mock_mongo):
    mock_mongo.users.find_one.return_value = None

    response = client.post(
        '/auth/login',
        data={'username': 'nobody', 'password': 'whatever'},
    )

    assert response.status_code == 302
    assert response.headers['Location'].endswith('/auth/login')
    assert 'Invalid username or password' in _flashed_messages(client)


def test_login_with_wrong_password_is_rejected(client, mock_mongo):
    mock_mongo.users.find_one.return_value = {
        '_id': 'abc123',
        'username': 'alice',
        'email': 'alice@example.com',
        'password_hash': generate_password_hash('correct-horse'),
    }

    response = client.post(
        '/auth/login',
        data={'username': 'alice', 'password': 'wrong-password'},
    )

    assert response.status_code == 302
    assert response.headers['Location'].endswith('/auth/login')
    assert 'Invalid username or password' in _flashed_messages(client)
    with client.session_transaction() as session:
        assert '_user_id' not in session


def test_login_success_logs_user_in_and_redirects_to_dashboard(client, mock_mongo):
    mock_mongo.users.find_one.return_value = {
        '_id': 'abc123',
        'username': 'alice',
        'email': 'alice@example.com',
        'password_hash': generate_password_hash('correct-horse'),
    }

    response = client.post(
        '/auth/login',
        data={'username': 'alice', 'password': 'correct-horse'},
    )

    assert response.status_code == 302
    assert response.headers['Location'].endswith('/dashboard/')
    with client.session_transaction() as session:
        assert session['_user_id'] == 'abc123'

def test_login_with_user_without_password_hash_is_rejected(client, mock_mongo):
    # A user document that has no password_hash must not crash the login.
    mock_mongo.users.find_one.return_value = {
        '_id': 'abc123',
        'username': 'alice',
        'email': 'alice@example.com',
    }

    response = client.post(
        '/auth/login',
        data={'username': 'alice', 'password': 'whatever'},
    )

    assert response.status_code == 302
    assert response.headers['Location'].endswith('/auth/login')
    assert 'Invalid username or password' in _flashed_messages(client)


def test_login_without_password_field_is_rejected(client, mock_mongo):
    # A POST that leaves the password field out must not crash the login.
    mock_mongo.users.find_one.return_value = {
        '_id': 'abc123',
        'username': 'alice',
        'email': 'alice@example.com',
        'password_hash': generate_password_hash('correct-horse'),
    }

    response = client.post('/auth/login', data={'username': 'alice'})

    assert response.status_code == 302
    assert response.headers['Location'].endswith('/auth/login')
    assert 'Invalid username or password' in _flashed_messages(client)
    with client.session_transaction() as session:
        assert '_user_id' not in session


# --- /auth/logout -----------------------------------------------------------

def test_logout_requires_login(client):
    response = client.get('/auth/logout')

    assert response.status_code == 302
    # login_required redirects with ?next=..., a plain logout redirect would not.
    assert '/auth/login?next=' in response.headers['Location']


def test_invalid_session_user_id_does_not_crash(client, mock_mongo):
    with client.session_transaction() as session:
        session['_user_id'] = 'not-a-valid-objectid'

    response = client.get('/dashboard/')

    assert response.status_code == 302
    assert '/auth/login?next=' in response.headers['Location']
    mock_mongo.users.find_one.assert_not_called()


def test_empty_session_user_id_does_not_query_db(client, mock_mongo):
    with client.session_transaction() as session:
        session['_user_id'] = ''

    response = client.get('/dashboard/')

    assert response.status_code == 302
    assert '/auth/login?next=' in response.headers['Location']
    mock_mongo.users.find_one.assert_not_called()


def test_valid_session_object_id_loads_user(client, mock_mongo):
    from bson.objectid import ObjectId

    user_oid = '5f0000000000000000000001'
    mock_mongo.users.find_one.return_value = {
        '_id': user_oid,
        'username': 'alice',
        'email': 'alice@example.com',
        'password_hash': 'unused',
    }
    mock_mongo.__getitem__.return_value.distinct.return_value = []
    with client.session_transaction() as session:
        session['_user_id'] = user_oid

    response = client.get('/dashboard/')

    assert response.status_code == 200
    mock_mongo.users.find_one.assert_called_once_with({'_id': ObjectId(user_oid)})


def test_register_rejects_whitespace_only_username_or_email(client, mock_mongo):
    for field in ('username', 'email'):
        response = client.post(
            '/auth/register',
            data=_register_form(**{field: '   \t  '}),
        )

        assert response.status_code == 302
        assert response.headers['Location'].endswith('/auth/register')
        assert 'Please fill in all fields.' in _flashed_messages(client)

    mock_mongo.users.find_one.assert_not_called()
    mock_mongo.users.insert_one.assert_not_called()


def test_register_strips_surrounding_whitespace_from_username_and_email(client, mock_mongo):
    mock_mongo.users.find_one.return_value = None

    response = client.post(
        '/auth/register',
        data=_register_form(username='  alice  ', email='  alice@example.com  '),
    )

    assert response.status_code == 302
    assert response.headers['Location'].endswith('/auth/login')
    stored = mock_mongo.users.insert_one.call_args[0][0]
    assert stored['username'] == 'alice'
    assert stored['email'] == 'alice@example.com'


def test_login_strips_username_whitespace_and_succeeds(client, mock_mongo):
    mock_mongo.users.find_one.return_value = {
        '_id': 'abc123',
        'username': 'alice',
        'email': 'alice@example.com',
        'password_hash': generate_password_hash('correct-horse'),
    }

    response = client.post(
        '/auth/login',
        data={'username': '  alice  ', 'password': 'correct-horse'},
    )

    assert response.status_code == 302
    assert response.headers['Location'].endswith('/dashboard/')
    mock_mongo.users.find_one.assert_called_once_with({'username': 'alice'})


def test_login_with_blank_username_or_password_skips_db_lookup(client, mock_mongo):
    for form in (
        {'username': '   ', 'password': 'correct-horse'},
        {'username': 'alice', 'password': ''},
        {'username': 'alice'},
    ):
        response = client.post('/auth/login', data=form)
        assert response.status_code == 302
        assert response.headers['Location'].endswith('/auth/login')
        assert 'Invalid username or password' in _flashed_messages(client)

    mock_mongo.users.find_one.assert_not_called()

