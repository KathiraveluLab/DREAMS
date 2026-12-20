from datetime import datetime, timedelta, timezone

import pytest

from dreams_app.core.graph.emotion_segmentation import segment_timeline_fixed_windows
from dreams_app.core.graph.emotion_timeline import EmotionEvent, EmotionTimeline

ANCHOR = datetime(2024, 1, 1)
HUNDRED_MS = timedelta(milliseconds=100)
MICROSECOND = timedelta(microseconds=1)


def _assert_preserves_events(timeline, segments):
    flattened = tuple(event for _, segment in segments for event in segment.events)
    assert flattened == timeline.events
    assert all(
        actual is original for actual, original in zip(flattened, timeline.events)
    )
    for window, segment in segments:
        assert segment.subject_id == timeline.subject_id
        assert segment.metadata is None
        assert all(
            window.start_time <= event.timestamp < window.end_time
            for event in segment.events
        )


def test_event_on_final_fractional_boundary_opens_next_window():
    events = tuple(
        EmotionEvent(ANCHOR + timedelta(milliseconds=offset), "positive")
        for offset in (200, 300)
    )
    timeline = EmotionTimeline("synthetic", events)

    segments = segment_timeline_fixed_windows(timeline, HUNDRED_MS, ANCHOR)

    assert [(window.index, segment.events) for window, segment in segments] == [
        (2, events[:1]),
        (3, events[1:]),
    ]
    _assert_preserves_events(timeline, segments)


def test_single_event_on_negative_fractional_boundary():
    timestamp = ANCHOR - timedelta(milliseconds=1100)
    timeline = EmotionTimeline("synthetic", (EmotionEvent(timestamp, "positive"),))

    segments = segment_timeline_fixed_windows(timeline, HUNDRED_MS, ANCHOR)

    [(window, _)] = segments
    assert (window.index, window.start_time, window.end_time) == (
        -11,
        timestamp,
        ANCHOR - timedelta(seconds=1),
    )
    _assert_preserves_events(timeline, segments)


@pytest.mark.parametrize(
    "anchor, first_index",
    [pytest.param(None, 0, id="default"), pytest.param(ANCHOR, 5, id="explicit")],
)
def test_includes_intervening_empty_windows(anchor, first_index):
    first = ANCHOR + timedelta(milliseconds=500)
    last = ANCHOR + timedelta(milliseconds=800)
    events = (EmotionEvent(first, "positive"), EmotionEvent(last, "negative"))
    timeline = EmotionTimeline("synthetic", events, metadata={"session": "test"})

    segments = segment_timeline_fixed_windows(timeline, HUNDRED_MS, anchor)

    assert [window.index for window, _ in segments] == list(
        range(first_index, first_index + 4)
    )
    assert [segment.events for _, segment in segments] == [
        events[:1],
        (),
        (),
        events[1:],
    ]
    assert segments[0][0].start_time == first
    assert segments[-1][0].start_time == last
    _assert_preserves_events(timeline, segments)


def test_empty_timeline_requires_explicit_anchor():
    timeline = EmotionTimeline("empty")

    assert segment_timeline_fixed_windows(timeline, HUNDRED_MS, ANCHOR) == []
    with pytest.raises(
        ValueError, match="Cannot segment empty timeline without anchor_time"
    ):
        segment_timeline_fixed_windows(timeline, HUNDRED_MS)


@pytest.mark.parametrize("duration", [timedelta(0), -MICROSECOND])
def test_rejects_nonpositive_window_duration(duration):
    with pytest.raises(ValueError, match="window_duration must be positive"):
        segment_timeline_fixed_windows(EmotionTimeline("empty"), duration, ANCHOR)


def test_rejects_duration_that_is_not_timedelta():
    with pytest.raises(TypeError, match="window_duration must be a timedelta"):
        segment_timeline_fixed_windows(EmotionTimeline("empty"), 0.1, ANCHOR)


def test_distant_microsecond_window_keeps_distinct_boundaries():
    offset_us = 2**53
    timestamp = ANCHOR + timedelta(microseconds=offset_us)
    timeline = EmotionTimeline("synthetic", (EmotionEvent(timestamp, "positive"),))

    # A single event keeps the occupied range to one window, even this far out.
    segments = segment_timeline_fixed_windows(timeline, MICROSECOND, ANCHOR)

    [(window, _)] = segments
    assert window.index == offset_us
    assert window.start_time == timestamp
    assert window.end_time == timestamp + MICROSECOND
    assert window.duration() == MICROSECOND
    _assert_preserves_events(timeline, segments)


@pytest.mark.parametrize(
    "tz",
    [
        pytest.param(None, id="naive"),
        pytest.param(timezone(timedelta(hours=5, minutes=30)), id="fixed-offset"),
    ],
)
@pytest.mark.parametrize("width_us", [1, 7, 100_000, 1_250_001])
def test_matches_half_open_containment_reference(tz, width_us):
    anchor = ANCHOR.replace(tzinfo=tz)
    width = timedelta(microseconds=width_us)

    # Walk the boundaries from the anchor with single timedelta steps.
    boundaries = {0: anchor}
    for index in range(1, 14):
        boundaries[index] = boundaries[index - 1] + width
        boundaries[-index] = boundaries[1 - index] - width

    timestamps = sorted(
        boundaries[index] + adjacent
        for index in (-11, -7, -1, 0, 2, 3, 5, 7, 10)
        for adjacent in (-MICROSECOND, timedelta(0), MICROSECOND)
    )
    # Preserve both observations at the same instant, including across fixed offsets.
    duplicate = timestamps[0]
    if tz is not None:
        duplicate = duplicate.astimezone(timezone(timedelta(hours=-4)))
    timestamps.insert(1, duplicate)
    timeline = EmotionTimeline(
        "synthetic",
        tuple(
            EmotionEvent(timestamp, "positive", source_id=str(i))
            for i, timestamp in enumerate(timestamps)
        ),
    )

    expected = []
    for index in range(-13, 13):
        start, end = boundaries[index], boundaries[index + 1]
        if end > timestamps[0] and start <= timestamps[-1]:
            events = tuple(
                event for event in timeline.events if start <= event.timestamp < end
            )
            expected.append((index, start, end, events))

    segments = segment_timeline_fixed_windows(timeline, width, anchor)

    assert [
        (window.index, window.start_time, window.end_time, segment.events)
        for window, segment in segments
    ] == expected
    _assert_preserves_events(timeline, segments)


def test_spring_forward_dst_preserves_event_for_utc_and_local_zone():
    from zoneinfo import ZoneInfo

    ny = ZoneInfo("America/New_York")
    anchor = datetime(2024, 3, 10, tzinfo=ny)
    instant = datetime(2024, 3, 10, 7, 30, tzinfo=timezone.utc)

    for stamp in (instant, instant.astimezone(ny)):
        timeline = EmotionTimeline("synthetic", (EmotionEvent(stamp, "positive"),))
        segments = segment_timeline_fixed_windows(timeline, timedelta(hours=1), anchor)

        assert [(window.index, len(segment.events)) for window, segment in segments] == [
            (2, 1)
        ]
        _assert_preserves_events(timeline, segments)


def test_fall_back_dst_separates_repeated_local_hours():
    from zoneinfo import ZoneInfo

    ny = ZoneInfo("America/New_York")
    anchor = datetime(2024, 11, 3, tzinfo=ny)
    first = datetime(2024, 11, 3, 1, 30, fold=0, tzinfo=ny)
    second = datetime(2024, 11, 3, 1, 30, fold=1, tzinfo=ny)
    timeline = EmotionTimeline(
        "synthetic",
        (EmotionEvent(first, "positive"), EmotionEvent(second, "negative")),
    )

    segments = segment_timeline_fixed_windows(timeline, timedelta(hours=1), anchor)

    assert [(window.index, len(segment.events)) for window, segment in segments] == [
        (1, 1),
        (2, 1),
    ]
    _assert_preserves_events(timeline, segments)
