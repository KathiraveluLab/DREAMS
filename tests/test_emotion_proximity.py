from datetime import datetime, timedelta, timezone

import pytest

from dreams_app.core.graph.emotion_proximity import (
    aggregate_window_scores,
    compare_timelines_distance,
    compute_timeline_self_similarity,
    segment_timeline_into_windows,
)
from dreams_app.core.graph.emotion_timeline import EmotionEvent, EmotionTimeline

ANCHOR = datetime(2024, 1, 1)
WINDOW = timedelta(milliseconds=100)


def _timeline(*observations: tuple[int, str]) -> EmotionTimeline:
    return EmotionTimeline(
        "synthetic",
        tuple(
            EmotionEvent(ANCHOR + timedelta(milliseconds=ms), label)
            for ms, label in observations
        ),
    )


@pytest.mark.parametrize(
    "width_us,offset_us,index",
    [
        (100_000, 200_000, 2),
        (100_000, 299_999, 2),
        (100_000, 300_000, 3),
        (100_000, 300_001, 3),
        (100_000, 500_000, 5),
        (100_000, 700_000, 7),
        (100_000, 1_000_000, 10),
        (100_000, -1_100_001, -12),
        (100_000, -1_100_000, -11),
        (100_000, -1_099_999, -11),
        (1, -5, -5),
        (1, -3, -3),
        (1, 1, 1),
        (1_000_000, -1_000_000, -1),
        (1_000_000, 999_999, 0),
        (1_000_000, 1_000_000, 1),
        (1_000_000, 1_000_001, 1),
    ],
)
def test_segment_uses_half_open_windows(width_us, offset_us, index):
    width = timedelta(microseconds=width_us)
    stamp = ANCHOR + timedelta(microseconds=offset_us)
    assert ANCHOR + index * width <= stamp < ANCHOR + (index + 1) * width
    event = EmotionEvent(stamp, "positive")
    timeline = EmotionTimeline("synthetic", (event,))

    assert segment_timeline_into_windows(timeline, width, ANCHOR) == {index: [event]}


@pytest.mark.parametrize(
    "anchor_time,indices",
    [
        pytest.param(None, (0, 3), id="default"),
        pytest.param(ANCHOR, (1, 4), id="explicit"),
    ],
)
def test_segment_respects_anchor_and_keeps_windows_sparse(anchor_time, indices):
    timeline = _timeline((100, "positive"), (400, "negative"))

    assert segment_timeline_into_windows(timeline, WINDOW, anchor_time) == {
        indices[0]: [timeline.events[0]],
        indices[1]: [timeline.events[1]],
    }


@pytest.mark.parametrize("ms,index", [(299, 2), (300, 3), (301, 3)])
def test_segment_assigns_equivalent_fixed_offset_timestamps_together(ms, index):
    anchor = ANCHOR.replace(tzinfo=timezone(timedelta(hours=5, minutes=30)))
    stamp = anchor + timedelta(milliseconds=ms)
    equivalent = stamp.astimezone(timezone(timedelta(hours=-4)))
    events = (EmotionEvent(stamp, "positive"), EmotionEvent(equivalent, "negative"))
    timeline = EmotionTimeline("synthetic", events)

    assert segment_timeline_into_windows(timeline, WINDOW, anchor) == {
        index: list(events)
    }


def test_aggregates_keep_adjacent_windows_separate():
    timeline = _timeline((200, "positive"), (300, "negative"))
    windows = segment_timeline_into_windows(timeline, WINDOW, ANCHOR)

    assert aggregate_window_scores(windows) == {2: 1.0, 3: -1.0}


def test_distance_uses_adjacent_windows():
    a = _timeline((200, "positive"))
    b = _timeline((300, "positive"))

    result = compare_timelines_distance(a, b, WINDOW, anchor_time=ANCHOR)

    assert (
        result["matched_windows"],
        result["mean_absolute_difference"],
        result["sum_squared_difference"],
    ) == (0, 1.0, 2.0)
    assert result["per_window_differences"] == {2: (1.0, 0.0, 1.0), 3: (0.0, 1.0, -1.0)}


def test_self_similarity_preserves_score_distribution():
    timeline = _timeline((0, "neutral"), (200, "positive"), (300, "negative"))

    assert compute_timeline_self_similarity(timeline, WINDOW) == {
        "window_scores": {0: 0.0, 2: 1.0, 3: -1.0},
        "score_range": (-1.0, 1.0),
        "score_variance": pytest.approx(2.0 / 3.0),
        "window_count": 3,
        "total_events": 3,
    }
