"""Additional regressions for elapsed-time fixed-window segmentation (#412)."""

from collections import Counter
from datetime import UTC, datetime, timedelta, timezone, tzinfo
from itertools import pairwise
from zoneinfo import ZoneInfo

import pytest

from dreams_app.core.graph.emotion_segmentation import segment_timeline_fixed_windows
from dreams_app.core.graph.emotion_timeline import EmotionEvent, EmotionTimeline


HOUR = timedelta(hours=1)
MICROSECOND = timedelta(microseconds=1)


class _EquivalentNewYork(tzinfo):
    """Equal, unhashable wrappers whose identity still affects comparisons."""

    __hash__ = None

    def __init__(self):
        self._zone = ZoneInfo("America/New_York")

    def __eq__(self, other):
        return isinstance(other, _EquivalentNewYork)

    def utcoffset(self, dt):
        return (
            self._zone.utcoffset(dt.replace(tzinfo=self._zone))
            if dt is not None
            else None
        )

    def dst(self, dt):
        return self._zone.dst(dt.replace(tzinfo=self._zone)) if dt is not None else None

    def tzname(self, dt):
        return (
            self._zone.tzname(dt.replace(tzinfo=self._zone))
            if dt is not None
            else None
        )

    def fromutc(self, dt):
        return self._zone.fromutc(dt.replace(tzinfo=self._zone)).replace(tzinfo=self)


def _timeline(stamps):
    return EmotionTimeline(
        "dst-review",
        tuple(
            EmotionEvent(stamp, "positive", source_id=str(i))
            for i, stamp in enumerate(stamps)
        ),
    )


def _assert_windows(segments, timeline, anchor, width, expected):
    """Check exact occurrence identities as well as the elapsed-time grid."""
    original = timeline.events
    assert [window.index for window, _ in segments] == list(expected)
    assert [window.index for window, _ in segments] == list(
        range(min(expected), max(expected) + 1)
    )
    actual = Counter(
        id(event) for _, segment in segments for event in segment.events
    )
    assert actual == Counter(map(id, original))
    for window, segment in segments:
        assert window.start_time.tzinfo is UTC
        assert window.end_time.tzinfo is UTC
        assert window.start_time == anchor.astimezone(UTC) + window.index * width
        assert window.duration() == width
        assert segment.subject_id == timeline.subject_id
        assert tuple(map(id, segment.events)) == tuple(
            id(original[i]) for i in expected[window.index]
        )
        assert all(window.contains(event.timestamp) for event in segment.events)
        assert all(
            not left.timestamp > right.timestamp
            for left, right in pairwise(segment.events)
        )
    for (left, _), (right, _) in pairwise(segments):
        assert left.end_time == right.start_time
    assert timeline.events is original


@pytest.mark.parametrize("custom", [False, True], ids=["zoneinfo", "custom-tzinfo"])
def test_fall_back_repair_sorts_each_timezone_identity_group(custom):
    """The unsorted b group makes a filtered subsequence invalid without sorting."""
    if custom:
        a, b = _EquivalentNewYork(), _EquivalentNewYork()
        assert a == b and a is not b
    else:
        a = ZoneInfo("America/New_York")
        b = ZoneInfo.no_cache(a.key)
        assert a is not b
    timeline = _timeline(
        [
            datetime(2024, 11, 3, 1, 30, tzinfo=a, fold=0),
            datetime(2024, 11, 3, 1, 50, tzinfo=b, fold=0),
            datetime(2024, 11, 3, 1, 40, tzinfo=a, fold=1),
            datetime(2024, 11, 3, 1, 45, tzinfo=a, fold=0),
            datetime(2024, 11, 3, 1, 30, tzinfo=b, fold=1),
        ]
    )
    anchor = datetime(2024, 11, 3, 5, 40, tzinfo=UTC)
    expected = {-1: (0,), 0: (3, 4, 1), 1: (2,)}
    segments = segment_timeline_fixed_windows(timeline, HOUR, anchor)
    _assert_windows(segments, timeline, anchor, HOUR, expected)
    repeated = segment_timeline_fixed_windows(timeline, HOUR, anchor)
    _assert_windows(repeated, timeline, anchor, HOUR, expected)


def test_default_anchor_preserves_first_input_instant_across_fall_back():
    ny = ZoneInfo("America/New_York")
    timeline = _timeline(
        [
            datetime(2024, 11, 3, 1, 15, tzinfo=ny, fold=1),
            datetime(2024, 11, 3, 1, 45, tzinfo=ny, fold=0),
        ]
    )
    width = timedelta(minutes=30)
    segments = segment_timeline_fixed_windows(timeline, width)
    _assert_windows(
        segments, timeline, timeline.events[0].timestamp, width, {-1: (1,), 0: (0,)}
    )


@pytest.mark.parametrize(
    ("instant", "index"),
    [
        (datetime(2024, 3, 10, 6, 30, tzinfo=UTC), -2),
        (datetime(2024, 3, 10, 7, tzinfo=UTC) - MICROSECOND, -2),
        (datetime(2024, 3, 10, 7, tzinfo=UTC), -1),
        (datetime(2024, 3, 10, 7, tzinfo=UTC) + MICROSECOND, -1),
        (datetime(2024, 3, 10, 7, 30, tzinfo=UTC), -1),
    ],
)
def test_negative_index_spring_forward_is_representation_independent(instant, index):
    ny = ZoneInfo("America/New_York")
    anchor = datetime(2024, 3, 10, 4, tzinfo=ny)
    for stamp in (instant, instant.astimezone(ny)):
        timeline = _timeline([stamp])
        segments = segment_timeline_fixed_windows(timeline, HOUR, anchor)
        _assert_windows(segments, timeline, anchor, HOUR, {index: (0,)})


@pytest.mark.parametrize(
    ("stamp", "width", "safe_anchor"),
    [
        (
            datetime.min.replace(tzinfo=timezone(timedelta(hours=5, minutes=30))),
            MICROSECOND,
            datetime(1, 1, 2, tzinfo=UTC),
        ),
        (
            datetime(
                9999,
                12,
                31,
                22,
                59,
                59,
                999999,
                tzinfo=timezone(timedelta(hours=-4)),
            ),
            timedelta(minutes=1),
            datetime(9999, 12, 30, tzinfo=UTC),
        ),
    ],
    ids=["utc-underflow", "utc-overflow"],
)
@pytest.mark.parametrize("explicit_anchor", [False, True])
def test_unrepresentable_utc_coordinate_raises(
    stamp, width, safe_anchor, explicit_anchor
):
    # A UTC-boundary API cannot represent an instant outside datetime's UTC range.
    timeline = _timeline([stamp])
    anchor = safe_anchor if explicit_anchor else None
    with pytest.raises(OverflowError):
        segment_timeline_fixed_windows(timeline, width, anchor)


@pytest.mark.parametrize("offset_minutes", [330, -240, 0])
def test_fixed_offset_boundaries_are_returned_in_utc(offset_minutes):
    zone = timezone(timedelta(minutes=offset_minutes))
    anchor = datetime(2024, 1, 1, 12, 30, tzinfo=zone)
    timeline = _timeline([anchor])
    segments = segment_timeline_fixed_windows(timeline, HOUR, anchor)
    _assert_windows(segments, timeline, anchor, HOUR, {0: (0,)})
    assert segments[0][0].start_time.isoformat() == anchor.astimezone(UTC).isoformat()


def test_reported_spring_forward_regression():
    ny = ZoneInfo("America/New_York")
    anchor = datetime(2024, 3, 10, tzinfo=ny)
    instant = datetime(2024, 3, 10, 7, 30, tzinfo=UTC)
    for stamp in (instant, instant.astimezone(ny)):
        timeline = _timeline([stamp])
        _assert_windows(
            segment_timeline_fixed_windows(timeline, HOUR, anchor),
            timeline,
            anchor,
            HOUR,
            {2: (0,)},
        )


def test_spring_forward_must_not_duplicate_events_in_overlapping_wall_windows():
    ny = ZoneInfo("America/New_York")
    anchor = datetime(2024, 3, 10, tzinfo=ny)
    event = EmotionEvent(datetime(2024, 3, 10, 7, 15, tzinfo=UTC), "positive")
    last = EmotionEvent(datetime(2024, 3, 10, 8, tzinfo=UTC), "negative")
    timeline = EmotionTimeline("repeated", (event, event, last))
    width = timedelta(minutes=30)
    _assert_windows(
        segment_timeline_fixed_windows(timeline, width, anchor),
        timeline,
        anchor,
        width,
        {4: (0, 1), 5: (), 6: (2,)},
    )


@pytest.mark.parametrize("fold", [0, 1])
def test_explicit_fall_back_anchor_keeps_its_fold_instant(fold):
    ny = ZoneInfo("America/New_York")
    anchor = datetime(2024, 11, 3, 1, 30, tzinfo=ny, fold=fold)
    first = datetime(2024, 11, 3, 5, 30, tzinfo=UTC)
    second = first + HOUR
    timeline = _timeline([first, second])
    _assert_windows(
        segment_timeline_fixed_windows(timeline, HOUR, anchor),
        timeline,
        anchor,
        HOUR,
        {-fold: (0,), 1 - fold: (1,)},
    )


@pytest.mark.parametrize(
    ("transition", "anchor"),
    [
        (
            datetime(2024, 10, 5, 15, 30, tzinfo=UTC),
            datetime(2024, 10, 5, 15, tzinfo=UTC),
        ),
        (
            datetime(2024, 4, 6, 15, tzinfo=UTC),
            datetime(2024, 4, 6, 14, 30, tzinfo=UTC),
        ),
    ],
    ids=["spring-forward", "fall-back"],
)
def test_lord_howe_half_hour_transition(transition, anchor):
    zone = ZoneInfo("Australia/Lord_Howe")
    anchor = anchor.astimezone(zone)
    width = timedelta(minutes=30)
    for local in (False, True):
        stamps = [transition - MICROSECOND, transition, transition + MICROSECOND]
        if local:
            stamps = [stamp.astimezone(zone) for stamp in stamps]
            # Fall-back reverses the local ordering; the input constructor uses
            # wall time for timestamps sharing one tzinfo object.
            stamps.sort()
        timeline = _timeline(stamps)
        expected = {0: [], 1: []}
        for position, stamp in enumerate(stamps):
            expected[int(stamp.astimezone(UTC) >= transition)].append(position)
        _assert_windows(
            segment_timeline_fixed_windows(timeline, width, anchor),
            timeline,
            anchor,
            width,
            expected,
        )


def _reference_windows(events, anchor, width):
    """Independent bounded oracle: walk interval boundaries, never divide."""
    aware = anchor.utcoffset() is not None

    def coordinate(stamp):
        return stamp.astimezone(UTC) if aware else stamp

    origin = coordinate(anchor)
    coordinates = [coordinate(event.timestamp) for event in events]
    first, last = min(coordinates), max(coordinates)
    start, index = origin, 0
    while start > first:
        start -= width
        index -= 1
    while start + width <= first:
        start += width
        index += 1
    result = []
    while start <= last:
        end = start + width
        expected = tuple(
            event
            for event, stamp in zip(events, coordinates)
            if start <= stamp < end
        )
        result.append((index, start, end, expected))
        start = end
        index += 1
    return result


def test_seeded_elapsed_grid_matches_independent_interval_reference():
    from random import Random

    rng = Random(412)
    ny = ZoneInfo("America/New_York")
    ny_distinct = ZoneInfo.no_cache(ny.key)
    lord_howe = ZoneInfo("Australia/Lord_Howe")
    zones = [UTC, ny, ny_distinct, lord_howe, timezone(timedelta(minutes=330))]
    centers = [
        datetime(2024, 3, 10, 7, tzinfo=UTC),
        datetime(2024, 11, 3, 6, tzinfo=UTC),
        datetime(2024, 4, 6, 15, tzinfo=UTC),
        datetime(2024, 10, 5, 15, 30, tzinfo=UTC),
    ]
    for case in range(600):
        center = centers[case % len(centers)]
        naive = case % 5 == 0
        if naive:
            center = center.replace(tzinfo=None)
        pool = []
        for position in range(rng.randint(8, 28)):
            stamp = center + timedelta(
                minutes=rng.randint(-90, 90), microseconds=rng.choice([-1, 0, 1])
            )
            if not naive:
                stamp = stamp.astimezone(rng.choice(zones))
            pool.append(
                EmotionEvent(
                    stamp,
                    rng.choice(["positive", "negative", "neutral"]),
                    score=0.5,
                    source_id=str(position),
                    metadata={"case": case},
                )
            )
        # Select a valid input according to native adjacent comparisons rather
        # than UTC sorting, so folds can reverse the absolute order.
        events = []
        while pool:
            available = [
                i
                for i, event in enumerate(pool)
                if not events or not events[-1].timestamp > event.timestamp
            ]
            if not available:
                break
            event = pool.pop(rng.choice(available))
            events.append(event)
            if rng.randrange(4) == 0:
                events.append(event)
        timeline = EmotionTimeline("reference", tuple(events))
        explicit = case % 3 != 0
        anchor = center if explicit else events[0].timestamp
        if explicit and not naive:
            anchor = anchor.astimezone(rng.choice(zones))
        width = rng.choice(
            [
                timedelta(minutes=7, microseconds=1),
                timedelta(minutes=30),
                HOUR,
                timedelta(hours=3),
                timedelta(days=1),
            ]
        )
        segments = segment_timeline_fixed_windows(
            timeline, width, anchor if explicit else None
        )
        expected = _reference_windows(timeline.events, anchor, width)
        assert len(segments) == len(expected)
        original_ids = Counter(map(id, timeline.events))
        assert Counter(id(e) for _, s in segments for e in s.events) == original_ids
        for (window, segment), (index, start, end, wanted) in zip(segments, expected):
            assert (window.index, window.start_time, window.end_time) == (
                index, start, end
            )
            assert window.duration() == width
            assert window.start_time.tzinfo is (None if naive else UTC)
            assert window.end_time.tzinfo is (None if naive else UTC)
            assert Counter(map(id, segment.events)) == Counter(map(id, wanted))
            assert all(window.contains(e.timestamp) for e in segment.events)
            assert all(
                not a.timestamp > b.timestamp for a, b in pairwise(segment.events)
            )
            if all(not a.timestamp > b.timestamp for a, b in pairwise(wanted)):
                assert tuple(map(id, segment.events)) == tuple(map(id, wanted))
        repeated = segment_timeline_fixed_windows(
            timeline, width, anchor if explicit else None
        )
        assert [tuple(map(id, s.events)) for _, s in repeated] == [
            tuple(map(id, s.events)) for _, s in segments
        ]
        assert tuple(map(id, timeline.events)) == tuple(map(id, events))
