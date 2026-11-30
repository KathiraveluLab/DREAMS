"""Tests for the data-backed cluster analysis dashboard page."""


USER_ID = "5f0000000000000000000001"
PARTICIPANT_ID = "participant-a"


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


def test_cluster_analysis_renders_stored_clusters(client, mock_mongo):
    _log_in(client, mock_mongo)
    mock_mongo["keywords"].find_one.return_value = {
        "user_id": PARTICIPANT_ID,
        "clustered_keywords": [
            {"keyword": "community garden", "sentiment": "positive_keywords", "cluster": 0},
            {"keyword": "neighborhood", "sentiment": "positive_keywords", "cluster": 0},
            {"keyword": "hospital", "sentiment": "negative_keywords", "cluster": 1},
            {"keyword": "<script>alert(1)</script>", "sentiment": "negative_keywords", "cluster": 1},
            {"keyword": "unmatched term", "sentiment": "negative_keywords", "cluster": "noise"},
        ],
    }

    response = client.get(f"/dashboard/user/{PARTICIPANT_ID}/cluster_analysis")

    assert response.status_code == 200
    html = response.get_data(as_text=True)
    assert "community garden" in html
    assert "neighborhood" in html
    assert "hospital" in html
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html
    assert "<script>alert(1)</script>" not in html
    assert "Cluster 0" in html
    assert "Cluster 1" in html
    assert "Cluster -1" not in html
    assert "Positive" in html
    assert "Negative" in html
    assert 'class="summary-value">2</div>' in html

    cluster_html, noise_html = html.split(
        '<section aria-label="Unclustered keywords"', 1
    )
    assert "unmatched term" not in cluster_html
    assert "unmatched term" in noise_html

    mock_mongo["keywords"].find_one.assert_called_once_with(
        {"user_id": PARTICIPANT_ID}
    )


def test_cluster_analysis_shows_empty_state_when_no_results(client, mock_mongo):
    _log_in(client, mock_mongo)
    mock_mongo["keywords"].find_one.return_value = None

    response = client.get(f"/dashboard/user/{PARTICIPANT_ID}/cluster_analysis")

    assert response.status_code == 200
    html = response.get_data(as_text=True)
    assert "No keyword clusters are available yet" in html
    assert "Home &amp; Daily Life" not in html
