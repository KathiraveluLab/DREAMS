"""Access control tests for GET /api/run_clustering."""

from unittest.mock import patch

import pytest

CLUSTER_FN = 'dreams_app.app.ingestion.routes.cluster_keywords_for_all_users'


def _log_in(client, mock_mongo, role=None):
    user_id = '5f0000000000000000000001'
    user_doc = {
        '_id': user_id,
        'username': 'alice',
        'email': 'alice@example.com',
        'password_hash': 'unused',
    }
    if role is not None:
        user_doc['role'] = role
    mock_mongo.users.find_one.return_value = user_doc
    with client.session_transaction() as session:
        session['_user_id'] = user_id


def test_run_clustering_requires_login(client):
    with patch(CLUSTER_FN) as cluster:
        response = client.get('/api/run_clustering')

    assert response.status_code == 302
    assert '/auth/login' in response.headers['Location']
    cluster.assert_not_called()


@pytest.mark.parametrize('role', [None, 'participant', 'provider', 'unknown'])
def test_run_clustering_rejects_non_admin_roles(client, mock_mongo, role):
    _log_in(client, mock_mongo, role=role)

    with patch(CLUSTER_FN) as cluster:
        response = client.get('/api/run_clustering')

    assert response.status_code == 403
    assert 'admin' in response.get_json()['error'].lower()
    cluster.assert_not_called()


def test_run_clustering_runs_for_admin(client, mock_mongo):
    _log_in(client, mock_mongo, role='admin')

    with patch(CLUSTER_FN) as cluster:
        response = client.get('/api/run_clustering')

    assert response.status_code == 200
    assert response.get_data(as_text=True) == 'Clustering done'
    cluster.assert_called_once()
