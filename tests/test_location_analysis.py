"""Tests for place-type trend aggregation and its dashboard view."""

from datetime import datetime, timedelta, timezone

import pytest

from dreams_app.core.extra.location_analysis import build_location_trend_summaries


USER_ID = "5f0000000000000000000001"
PARTICIPANT_ID = "participant-a"


def _scores(hope):
    return {
        "Connectedness": 0.4,
        "Hope": hope,
        "Identity": 0.2,
        "Meaning": 0.3,
        "Empowerment": 0.1,
    }


def _post(timestamp, place_type, scores):
    return {
        "timestamp": timestamp,
        "location": {"place_category": place_type},
        "chime_analysis": {"scores": scores},
    }


@pytest.fixture
def simultaneous_park_posts():
    timestamp = datetime(2026, 1, 1, 12)
    return [
        _post(timestamp, "park", _scores(0.1) | {"Connectedness": 0.6}),
        _post(timestamp, "park", _scores(0.6) | {"Connectedness": 0.1}),
    ]


@pytest.fixture
def declining_hope_posts():
    """Three visits where Hope falls. Like the model's scores, each visit adds up to 1."""
    visits = [
        {"Connectedness": 0.1, "Hope": 0.7, "Identity": 0.05, "Meaning": 0.1, "Empowerment": 0.05},
        {"Connectedness": 0.1, "Hope": 0.4, "Identity": 0.1, "Meaning": 0.3, "Empowerment": 0.1},
        {"Connectedness": 0.2, "Hope": 0.1, "Identity": 0.1, "Meaning": 0.5, "Empowerment": 0.1},
    ]
    return [
        _post(datetime(2026, 1, day), "park", scores)
        for day, scores in enumerate(visits, start=1)
    ]


def _log_in(client, mock_mongo):
    mock_mongo.users.find_one.return_value = {
        "_id": USER_ID,
        "username": "researcher",
        "email": "researcher@example.com",
        "password_hash": "unused",
        "role": "admin",
    }
    with client.session_transaction() as session:
        session["_user_id"] = USER_ID


def test_location_summaries_group_posts_and_describe_chime_trend():
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    posts = [
        _post(start + timedelta(days=14), "park", _scores(0.8)),
        _post(start, "park", _scores(0.4)),
        _post(start + timedelta(days=2), "hospital", _scores(0.6)),
    ]

    summaries = build_location_trend_summaries(posts)

    assert [item["place_type"] for item in summaries] == ["park", "hospital"]
    park = summaries[0]
    assert park["visit_count"] == 2
    assert park["average_chime_scores"]["Hope"] == 0.6
    assert park["highest_average_dimension"] == "Hope"
    assert park["trends"] == [
        {"dimension": "Hope", "direction": "increasing", "slope": 0.4},
    ]
    assert summaries[1]["trends"] is None


def test_location_summaries_suppress_trends_for_simultaneous_visits(simultaneous_park_posts):
    a, b = simultaneous_park_posts
    first, = build_location_trend_summaries([a, b])
    second, = build_location_trend_summaries([b, a])

    assert first["visit_count"] == second["visit_count"] == 2
    assert first["trends"] is second["trends"] is None
    assert first == second


def test_location_summaries_average_simultaneous_visits_for_the_slope(simultaneous_park_posts):
    a, b = simultaneous_park_posts
    later = _post(a["timestamp"] + timedelta(hours=2), "park", _scores(0.75))

    for posts in ([a, b, later], [b, a, later]):
        summary, = build_location_trend_summaries(posts)

        assert summary["visit_count"] == 3
        assert summary["average_chime_scores"]["Hope"] == 0.4833
        assert summary["trends"] == [
            {"dimension": "Hope", "direction": "increasing", "slope": pytest.approx(0.40)},
        ]


def test_location_summaries_report_a_decline_next_to_the_rise(declining_hope_posts):
    summary, = build_location_trend_summaries(declining_hope_posts)

    assert summary["trends"] == [
        {"dimension": "Meaning", "direction": "increasing", "slope": 0.2},
        {"dimension": "Hope", "direction": "decreasing", "slope": -0.3},
    ]


@pytest.mark.parametrize("hope_change, expected", [
    # The other four scores share the change, so each of them moves too little to report.
    (-0.03, [{"dimension": "Hope", "direction": "decreasing", "slope": -0.03}]),
    (-0.004, []),
])
def test_location_summaries_leave_out_small_changes(hope_change, expected):
    def scores(change):
        return dict.fromkeys(_scores(0), 0.15 - change / 4) | {"Hope": 0.4 + change}

    summary, = build_location_trend_summaries([
        _post(datetime(2026, 1, 1), "park", scores(0)),
        _post(datetime(2026, 1, 2), "park", scores(hope_change)),
    ])

    assert summary["trends"] == expected


def test_location_summaries_group_equivalent_timestamps():
    timestamp = datetime(2026, 1, 1, 12)
    posts = [
        _post(timestamp, "park", _scores(0.1)),
        _post(timestamp.replace(tzinfo=timezone.utc), "park", _scores(0.4)),
        _post("2026-01-01T03:00:00-09:00", "park", _scores(0.7)),
    ]

    summary, = build_location_trend_summaries(posts)

    assert summary["visit_count"] == 3
    assert summary["trends"] is None


def test_location_summaries_do_not_use_yes_as_a_place_type():
    """OpenStreetMap types a building or office as "yes" when its kind isn't recorded."""
    def visit(day, category, osm_type):
        post = _post(datetime(2026, 1, day), osm_type, _scores(0.4))
        post["location"]["place_type"] = category
        return post

    summaries = build_location_trend_summaries([
        visit(1, "building", "yes"),
        visit(2, "building", "yes"),
        visit(3, "office", "yes"),
        visit(4, "leisure", "park"),
    ])

    assert {item["place_type"]: item["visit_count"] for item in summaries} == {
        "building": 2, "office": 1, "park": 1,
    }


def test_location_summaries_skip_posts_without_complete_analysis_data():
    start = datetime(2026, 1, 1)
    posts = [
        _post(start, "park", _scores(0.6)),
        _post(start, "hospital", {"Hope": 0.8}),
        {
            "timestamp": "not-a-timestamp",
            "location": {"place_category": "park"},
            "chime_analysis": {"scores": _scores(0.7)},
        },
        {
            "timestamp": start,
            "location": {"lat": 61.2, "lon": -149.9},
            "chime_analysis": {"scores": _scores(0.7)},
        },
    ]

    summaries = build_location_trend_summaries(posts)

    assert len(summaries) == 1
    assert summaries[0]["place_type"] == "park"
    assert summaries[0]["visit_count"] == 1
    assert summaries[0]["trends"] is None
    assert not any(
        {"lat", "lon", "address", "display_name"} & set(summary)
        for summary in summaries
    )


def test_location_analysis_page_uses_only_projected_aggregates(client, mock_mongo):
    _log_in(client, mock_mongo)
    posts = mock_mongo["posts"]
    posts.find.return_value.sort.return_value = [
        _post(datetime(2026, 1, 1), "park", _scores(0.4)),
        _post(datetime(2026, 1, 15), "park", _scores(0.8)),
    ]

    response = client.get(
        f"/dashboard/user/{PARTICIPANT_ID}/location_analysis"
    )

    assert response.status_code == 200
    html = response.get_data(as_text=True)
    assert "Place-Type Trends" in html
    assert "2 eligible visits" in html
    assert "Hope" in html
    assert "increasing" in html
    assert "61.2" not in html
    assert "149.9" not in html
    assert "Anchorage" not in html

    posts.find.assert_called_once_with(
        {"user_id": PARTICIPANT_ID},
        {
            "_id": 0,
            "timestamp": 1,
            "location.place_category": 1,
            "location.place_type": 1,
            "chime_analysis.scores": 1,
        },
    )


def test_location_analysis_page_shows_a_decline(client, mock_mongo, declining_hope_posts):
    _log_in(client, mock_mongo)
    mock_mongo["posts"].find.return_value.sort.return_value = declining_hope_posts

    response = client.get(f"/dashboard/user/{PARTICIPANT_ID}/location_analysis")

    html = response.get_data(as_text=True)
    assert "score is increasing" in html
    assert "score is decreasing" in html


def test_location_analysis_page_says_when_scores_are_stable(client, mock_mongo):
    _log_in(client, mock_mongo)
    mock_mongo["posts"].find.return_value.sort.return_value = [
        _post(datetime(2026, 1, day), "park", _scores(0.4)) for day in (1, 2)
    ]

    response = client.get(f"/dashboard/user/{PARTICIPANT_ID}/location_analysis")

    assert "all CHIME scores are stable" in response.get_data(as_text=True)


@pytest.mark.parametrize("days, expected", [
    ((1, 2), "Trend based on 2 photos."),
    ((1, 1, 2), "Trend based on 3 photos taken at 2 different times."),
    ((1,), None),
    ((1, 1), None),
])
def test_location_analysis_page_says_how_much_a_trend_rests_on(client, mock_mongo, days, expected):
    _log_in(client, mock_mongo)
    mock_mongo["posts"].find.return_value.sort.return_value = [
        _post(datetime(2026, 1, day), "park", _scores(0.4)) for day in days
    ]

    response = client.get(f"/dashboard/user/{PARTICIPANT_ID}/location_analysis")

    text = " ".join(response.get_data(as_text=True).split())
    if expected is None:
        assert "Trend based on" not in text
    else:
        assert expected in text


def test_location_analysis_page_requires_distinct_visit_times(client, mock_mongo, simultaneous_park_posts):
    _log_in(client, mock_mongo)
    mock_mongo["posts"].find.return_value.sort.return_value = simultaneous_park_posts

    response = client.get(f"/dashboard/user/{PARTICIPANT_ID}/location_analysis")

    assert response.status_code == 200
    html = response.get_data(as_text=True)
    assert "2 eligible visits" in html
    assert "score is increasing" not in html
    assert "score is decreasing" not in html
    assert "Visits at two distinct times are needed to describe a trend." in html


def test_location_analysis_page_shows_empty_state(client, mock_mongo):
    _log_in(client, mock_mongo)
    mock_mongo["posts"].find.return_value.sort.return_value = []

    response = client.get(
        f"/dashboard/user/{PARTICIPANT_ID}/location_analysis"
    )

    assert response.status_code == 200
    assert "No location trends are available yet" in response.get_data(as_text=True)
