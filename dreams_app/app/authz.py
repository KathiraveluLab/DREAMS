"""Authorization helpers for participant-scoped DREAMS data."""

from functools import wraps

from flask import abort, current_app
from flask_login import current_user


def can_access_participant(participant_id):
    """Return whether the signed-in account may access participant data."""
    if (
        not current_user.is_authenticated
        or not isinstance(participant_id, str)
        or not participant_id
    ):
        return False

    role = getattr(current_user, "role", None)
    if role == "admin":
        return True

    if role == "participant":
        return participant_id == current_user.participant_id

    if role == "provider":
        assignment = current_app.mongo["participant_assignments"].find_one(
            {
                "provider_id": str(current_user.get_id()),
                "participant_id": participant_id,
            }
        )
        return assignment is not None

    return False


def accessible_participant_ids():
    """List existing participant IDs visible to the signed-in account."""
    if not current_user.is_authenticated:
        return []

    role = getattr(current_user, "role", None)
    if role == "admin":
        participant_ids = current_app.mongo["posts"].distinct("user_id")
    elif role == "provider":
        participant_ids = current_app.mongo["participant_assignments"].distinct(
            "participant_id",
            {"provider_id": str(current_user.get_id())},
        )
    elif role == "participant" and current_user.participant_id:
        participant_ids = current_app.mongo["posts"].distinct(
            "user_id",
            {"user_id": current_user.participant_id},
        )
    else:
        return []

    return [
        participant_id
        for participant_id in participant_ids
        if isinstance(participant_id, str) and participant_id
    ]


def participant_access_required(parameter_name):
    """Reject a route before it accesses data for an unauthorized participant."""

    def decorator(view):
        @wraps(view)
        def wrapped(*args, **kwargs):
            participant_id = kwargs.get(parameter_name)
            if not can_access_participant(participant_id):
                abort(403)
            return view(*args, **kwargs)

        return wrapped

    return decorator
