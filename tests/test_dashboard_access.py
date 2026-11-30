"""Authorization tests for participant-scoped dashboard and analytics routes."""

from unittest.mock import MagicMock, patch

import pytest


ACCOUNT_ID = "5f0000000000000000000001"
PARTICIPANT_A = "participant-a"
PARTICIPANT_B = "participant-b"


def _collections(mock_mongo):
    collections = {
        "posts": MagicMock(),
        "keywords": MagicMock(),
        "thematic_analysis": MagicMock(),
        "participant_assignments": MagicMock(),
    }
    mock_mongo.__getitem__.side_effect = collections.__getitem__
    collections["participant_assignments"].find_one.return_value = None
    return collections


def _log_in(
    client,
    mock_mongo,
    *,
    role="participant",
    participant_id=PARTICIPANT_A,
):
    mock_mongo.users.find_one.return_value = {
        "_id": ACCOUNT_ID,
        "username": "alice",
        "email": "alice@example.com",
        "password_hash": "unused",
        "role": role,
        "participant_id": participant_id,
    }
    with client.session_transaction() as session:
        session["_user_id"] = ACCOUNT_ID


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("get", f"/dashboard/user/{PARTICIPANT_B}"),
        ("get", f"/dashboard/clusters/{PARTICIPANT_B}"),
        ("post", f"/dashboard/refresh_thematic/{PARTICIPANT_B}"),
        ("get", f"/api/analytics/graph-metrics/{PARTICIPANT_B}"),
        ("get", f"/dashboard/user/{PARTICIPANT_B}/narrative"),
        ("get", f"/dashboard/user/{PARTICIPANT_B}/cluster_analysis"),
    ],
)
def test_participant_cannot_access_another_participant_before_data_access(
    client, mock_mongo, method, path
):
    collections = _collections(mock_mongo)
    _log_in(client, mock_mongo)

    with patch(
        "dreams_app.app.dashboard.main.generate"
    ) as generate:
        response = getattr(client, method)(path)

    assert response.status_code == 403
    collections["posts"].find.assert_not_called()
    collections["keywords"].find_one.assert_not_called()
    generate.assert_not_called()


def test_participant_can_access_own_pseudonymous_participant_id(
    client, mock_mongo
):
    _collections(mock_mongo)
    _log_in(client, mock_mongo, participant_id=PARTICIPANT_A)

    response = client.get(f"/dashboard/user/{PARTICIPANT_A}/narrative")

    assert response.status_code == 200


def test_provider_can_access_an_assigned_participant(client, mock_mongo):
    collections = _collections(mock_mongo)
    _log_in(
        client,
        mock_mongo,
        role="provider",
        participant_id=None,
    )
    collections["participant_assignments"].find_one.return_value = {
        "provider_id": ACCOUNT_ID,
        "participant_id": PARTICIPANT_B,
    }

    response = client.get(f"/dashboard/user/{PARTICIPANT_B}/narrative")

    assert response.status_code == 200
    collections["participant_assignments"].find_one.assert_called_once_with(
        {
            "provider_id": ACCOUNT_ID,
            "participant_id": PARTICIPANT_B,
        }
    )


def test_unassigned_provider_is_denied_before_participant_data_access(
    client, mock_mongo
):
    collections = _collections(mock_mongo)
    _log_in(client, mock_mongo, role="provider", participant_id=None)

    response = client.post(f"/dashboard/refresh_thematic/{PARTICIPANT_B}")

    assert response.status_code == 403
    collections["participant_assignments"].find_one.assert_called_once_with(
        {
            "provider_id": ACCOUNT_ID,
            "participant_id": PARTICIPANT_B,
        }
    )
    collections["keywords"].find_one.assert_not_called()


def test_admin_can_access_any_participant(client, mock_mongo):
    _collections(mock_mongo)
    _log_in(client, mock_mongo, role="admin", participant_id=None)

    response = client.get(f"/dashboard/user/{PARTICIPANT_B}/narrative")

    assert response.status_code == 200


def test_unknown_role_cannot_access_participant_data(client, mock_mongo):
    collections = _collections(mock_mongo)
    _log_in(client, mock_mongo, role="researcher", participant_id=PARTICIPANT_A)

    response = client.get(f"/dashboard/user/{PARTICIPANT_A}/narrative")

    assert response.status_code == 403
    collections["posts"].find.assert_not_called()


def test_dashboard_lists_only_participants_the_account_can_access(
    client, mock_mongo
):
    collections = _collections(mock_mongo)
    _log_in(client, mock_mongo, participant_id=PARTICIPANT_A)
    collections["posts"].distinct.return_value = [PARTICIPANT_A]

    response = client.get("/dashboard/")

    assert response.status_code == 200
    assert f"/dashboard/user/{PARTICIPANT_A}" in response.get_data(as_text=True)
    assert f"/dashboard/user/{PARTICIPANT_B}" not in response.get_data(as_text=True)
    collections["posts"].distinct.assert_called_once_with(
        "user_id",
        {"user_id": PARTICIPANT_A},
    )


def test_provider_dashboard_lists_only_assigned_participants(client, mock_mongo):
    collections = _collections(mock_mongo)
    _log_in(client, mock_mongo, role="provider", participant_id=None)
    collections["participant_assignments"].distinct.return_value = [PARTICIPANT_B]

    response = client.get("/dashboard/")

    assert response.status_code == 200
    html = response.get_data(as_text=True)
    assert f"/dashboard/user/{PARTICIPANT_B}" in html
    assert f"/dashboard/user/{PARTICIPANT_A}" not in html
    collections["participant_assignments"].distinct.assert_called_once_with(
        "participant_id",
        {"provider_id": ACCOUNT_ID},
    )


def test_admin_dashboard_lists_all_participants(client, mock_mongo):
    collections = _collections(mock_mongo)
    _log_in(client, mock_mongo, role="admin", participant_id=None)
    collections["posts"].distinct.return_value = [PARTICIPANT_A, PARTICIPANT_B]

    response = client.get("/dashboard/")

    assert response.status_code == 200
    html = response.get_data(as_text=True)
    assert f"/dashboard/user/{PARTICIPANT_A}" in html
    assert f"/dashboard/user/{PARTICIPANT_B}" in html
    collections["posts"].distinct.assert_called_once_with("user_id")
