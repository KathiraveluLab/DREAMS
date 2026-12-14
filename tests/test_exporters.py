"""Tests for the EmotionTimeline export helpers."""

from datetime import datetime

from dreams_app.app.exporters import timeline_events_summary, timeline_to_csv_rows
from dreams_app.core.graph.emotion_timeline import EmotionEvent, EmotionTimeline


def _timeline():
    return EmotionTimeline(
        subject_id="alice",
        events=(
            EmotionEvent(timestamp=datetime(2026, 1, 1), emotion_label="negative", score=0.8),
            EmotionEvent(timestamp=datetime(2026, 1, 2), emotion_label="positive", score=0.9),
        ),
    )


def test_csv_rows_has_one_row_per_event():
    rows = timeline_to_csv_rows(_timeline())

    assert [row["emotion_label"] for row in rows] == ["negative", "positive"]
    assert rows[0] == {
        "subject_id": "alice",
        "timestamp": "2026-01-01T00:00:00",
        "emotion_label": "negative",
        "score": 0.8,
        "source_id": None,
    }


def test_summary_reports_count_and_time_span():
    summary = timeline_events_summary(_timeline())

    assert summary["event_count"] == 2
    assert summary["time_span_seconds"] == 86400
    assert summary["first_event"] == "2026-01-01T00:00:00"
    assert summary["last_event"] == "2026-01-02T00:00:00"


def test_summary_of_empty_timeline():
    summary = timeline_events_summary(EmotionTimeline(subject_id="alice", events=()))

    assert summary["event_count"] == 0
    assert summary["events"] == []
    assert summary["first_event"] is None


def test_csv_rows_of_empty_timeline():
    timeline = EmotionTimeline(subject_id="alice", events=())
    rows = timeline_to_csv_rows(timeline)

    assert rows == []


def test_summary_of_single_event():
    event = EmotionEvent(timestamp=datetime(2026, 1, 1), emotion_label="positive", score=0.9)
    timeline = EmotionTimeline(subject_id="alice", events=(event,))
    summary = timeline_events_summary(timeline)

    assert summary["event_count"] == 1
    assert summary["time_span_seconds"] == 0.0


def test_summary_keeps_events_and_metadata():
    event = EmotionEvent(
        timestamp=datetime(2026, 1, 1),
        emotion_label="positive",
        score=0.9,
        metadata={"place": "beach"},
    )
    timeline = EmotionTimeline(subject_id="alice", events=(event,), metadata={"source": "test"})
    summary = timeline_events_summary(timeline)

    assert summary["metadata"] == {"source": "test"}
    assert summary["events"][0]["emotion_label"] == "positive"
    assert summary["events"][0]["metadata"] == {"place": "beach"}
