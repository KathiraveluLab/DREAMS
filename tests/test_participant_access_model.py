"""Tests for participant identity and role-based access policy helpers."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from bson.objectid import ObjectId

from dreams_app.app.authz import (
    accessible_participant_ids,
    can_access_participant,
)
from dreams_app.app.models import User


ACCOUNT_ID = "5f0000000000000000000001"
PARTICIPANT_ID = "participant-a"
OTHER_PARTICIPANT_ID = "participant-b"


def test_legacy_participant_account_defaults_to_its_account_id():
    user = User({"_id": ACCOUNT_ID, "username": "alice"})

    assert user.role == "participant"
    assert user.participant_id == ACCOUNT_ID


def test_participant_account_uses_explicit_pseudonymous_id():
    user = User({
        "_id": ACCOUNT_ID,
        "role": "participant",
        "participant_id": PARTICIPANT_ID,
    })

    assert user.participant_id == PARTICIPANT_ID


def test_provider_without_assignment_is_denied(app):
    app.mongo = {"participant_assignments": MagicMock()}
    user = SimpleNamespace(
        is_authenticated=True,
        role="provider",
        get_id=lambda: ACCOUNT_ID,
    )
    app.mongo["participant_assignments"].find_one.return_value = None

    with app.app_context(), patch("dreams_app.app.authz.current_user", user):
        assert can_access_participant(PARTICIPANT_ID) is False

    app.mongo["participant_assignments"].find_one.assert_called_once_with({
        "provider_id": ACCOUNT_ID,
        "participant_id": PARTICIPANT_ID,
    })


def test_provider_with_assignment_is_allowed(app):
    assignments = MagicMock()
    assignments.find_one.return_value = {
        "provider_id": ACCOUNT_ID,
        "participant_id": PARTICIPANT_ID,
    }
    app.mongo = {"participant_assignments": assignments}
    user = SimpleNamespace(
        is_authenticated=True,
        role="provider",
        get_id=lambda: ACCOUNT_ID,
    )

    with app.app_context(), patch("dreams_app.app.authz.current_user", user):
        assert can_access_participant(PARTICIPANT_ID) is True


def test_participant_cannot_access_another_participant():
    user = SimpleNamespace(
        is_authenticated=True,
        role="participant",
        participant_id=PARTICIPANT_ID,
    )

    with patch("dreams_app.app.authz.current_user", user):
        assert can_access_participant(OTHER_PARTICIPANT_ID) is False


def test_admin_can_access_any_nonempty_participant_id():
    user = SimpleNamespace(
        is_authenticated=True,
        role="admin",
        get_id=lambda: ACCOUNT_ID,
    )

    with patch("dreams_app.app.authz.current_user", user):
        assert can_access_participant(PARTICIPANT_ID) is True
        assert can_access_participant("") is False


def test_unknown_role_is_denied():
    user = SimpleNamespace(
        is_authenticated=True,
        role="researcher",
        participant_id=PARTICIPANT_ID,
    )

    with patch("dreams_app.app.authz.current_user", user):
        assert can_access_participant(PARTICIPANT_ID) is False


def test_participant_list_is_limited_to_its_linked_id(app):
    posts = MagicMock()
    posts.distinct.return_value = [PARTICIPANT_ID]
    app.mongo = {"posts": posts}
    user = SimpleNamespace(
        is_authenticated=True,
        role="participant",
        participant_id=PARTICIPANT_ID,
    )

    with app.app_context(), patch("dreams_app.app.authz.current_user", user):
        assert accessible_participant_ids() == [PARTICIPANT_ID]

    posts.distinct.assert_called_once_with(
        "user_id", {"user_id": PARTICIPANT_ID}
    )


def test_registration_assigns_participant_role_and_ignores_submitted_role(
    client, mock_mongo
):
    mock_mongo.users.find_one.return_value = None

    response = client.post(
        "/auth/register",
        data={
            "username": "alice",
            "email": "alice@example.com",
            "password": "correct-horse",
            "role": "admin",
            "participant_id": OTHER_PARTICIPANT_ID,
        },
    )

    assert response.status_code == 302
    stored = mock_mongo.users.insert_one.call_args.args[0]
    assert isinstance(stored["_id"], ObjectId)
    assert stored["role"] == "participant"
    assert stored["participant_id"] == str(stored["_id"])
