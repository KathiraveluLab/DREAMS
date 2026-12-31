from collections import Counter
from datetime import datetime, timedelta, timezone, tzinfo
from itertools import chain, pairwise
from random import Random
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import pytest

from dreams_app.core.graph.emotion_segmentation import (
    TimeWindow,
    segment_timeline_by_gaps,
    segment_timeline_fixed_windows,
)
from dreams_app.core.graph.emotion_timeline import EmotionEvent, EmotionTimeline

ANCHOR = datetime(2024, 1, 1)
HOUR = timedelta(hours=1)
TICK = timedelta(microseconds=1)
SPRING = datetime(2024, 3, 10, 7, tzinfo=timezone.utc)
FALL = datetime(2024, 11, 3, 6, tzinfo=timezone.utc)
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

    segments = segment_timeline_fixed_windows(timeline, width, anchor)
    _assert_grid(timeline, width, anchor, segments)
    _assert_preserves_events(timeline, segments)


def _zone(key):
    try:
        return ZoneInfo(key)
    except ZoneInfoNotFoundError:
        pytest.skip("IANA timezone data is unavailable")


@pytest.fixture
def ny():
    return _zone("America/New_York")


def _events(*stamps):
    return tuple(
        EmotionEvent(stamp, "positive", 0.5, str(i), {"marker": i})
        for i, stamp in enumerate(stamps)
    )


def _identities(events):
    return tuple(map(id, events))


def _coordinate(stamp):
    return stamp.astimezone(timezone.utc) if stamp.utcoffset() is not None else stamp


def _native_order(events):
    return all(
        not (left.timestamp > right.timestamp) for left, right in pairwise(events)
    )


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
            self._zone.tzname(dt.replace(tzinfo=self._zone)) if dt is not None else None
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


class _NaiveOffset(tzinfo):
    def utcoffset(self, stamp):
        return None


class _PartiallyAwareOffset(tzinfo):
    """Return a known offset only on the second day of the month."""

    def utcoffset(self, stamp):
        return HOUR if stamp is not None and stamp.day == 2 else None


def _assert_grid(timeline, duration, anchor, segments):
    """Step interval boundaries and compare containment without index division."""
    origin = _coordinate(anchor)
    coordinates = [_coordinate(event.timestamp) for event in timeline.events]
    first, last = min(coordinates), max(coordinates)
    start, index = origin, 0
    while start > first:
        start -= duration
        index -= 1
    while start + duration <= first:
        start += duration
        index += 1

    expected = []
    while start <= last:
        end = start + duration
        members = tuple(
            event
            for event, stamp in zip(timeline.events, coordinates)
            if start <= stamp < end
        )
        expected.append((index, start, end, members))
        start, index = end, index + 1

    assert len(segments) == len(expected)
    assert Counter(id(e) for _, segment in segments for e in segment.events) == Counter(
        map(id, timeline.events)
    )
    for (window, segment), (index, start, end, members) in zip(segments, expected):
        assert (window.index, window.start_time, window.end_time) == (index, start, end)
        assert window.start_time.tzinfo is origin.tzinfo
        assert window.end_time.tzinfo is origin.tzinfo
        assert window.duration() == duration
        assert window.contains(start) and not window.contains(end)
        assert all(window.contains(event.timestamp) for event in segment.events)
        assert Counter(_identities(segment.events)) == Counter(_identities(members))
        assert segment.subject_id == timeline.subject_id
        assert segment.metadata is None
        assert _native_order(segment.events)
        if _native_order(members):
            assert _identities(segment.events) == _identities(members)
    assert all(a[0].end_time == b[0].start_time for a, b in pairwise(segments))


@pytest.mark.parametrize("default_anchor", [False, True])
def test_spring_forward_preserves_every_occurrence(ny, default_anchor):
    midnight = datetime(2024, 3, 10, tzinfo=ny)
    earlier, repeated, later = _events(
        midnight, SPRING + timedelta(minutes=15), datetime(2024, 3, 10, 4, tzinfo=ny)
    )
    equal_event = EmotionEvent(
        repeated.timestamp,
        repeated.emotion_label,
        repeated.score,
        repeated.source_id,
        repeated.metadata,
    )
    assert equal_event == repeated and equal_event is not repeated
    events = earlier, repeated, equal_event, repeated, later
    timeline = EmotionTimeline("spring", events)
    duration = timedelta(minutes=30)
    original_metadata = [event.metadata.copy() for event in events]

    segments = segment_timeline_fixed_windows(
        timeline, duration, None if default_anchor else midnight
    )

    _assert_grid(timeline, duration, midnight, segments)
    assert [window.index for window, part in segments if part.events] == [0, 4, 6]
    assert timeline.events is events
    assert [event.metadata for event in events] == original_metadata


@pytest.mark.parametrize("transition", [SPRING, FALL], ids=["spring", "fall"])
@pytest.mark.parametrize(
    "duration",
    [TICK, timedelta(milliseconds=137), HOUR],
    ids=["microsecond", "fractional", "hour"],
)
def test_boundary_instants_receive_the_same_elapsed_index(ny, transition, duration):
    anchor = transition.astimezone(ny)
    another_ny = ZoneInfo.no_cache(ny.key)
    transitions = transition - TICK, transition, transition + TICK
    for stamp, index in zip(transitions, (-1, 0, int(duration == TICK))):
        for zone in (ny, timezone.utc, another_ny):
            # A singleton also bounds the old implementation's subsecond grid.
            timeline = EmotionTimeline("boundary", _events(stamp.astimezone(zone)))
            segments = segment_timeline_fixed_windows(timeline, duration, anchor)
            _assert_grid(timeline, duration, anchor, segments)
            assert segments[0][0].index == index


@pytest.mark.parametrize("fold", [0, 1])
def test_fall_back_anchor_keeps_its_explicit_occurrence(ny, fold):
    anchor = datetime(2024, 11, 3, 1, 30, tzinfo=ny, fold=fold)
    first, second = _events(
        datetime(2024, 11, 3, 1, 30, tzinfo=ny, fold=0),
        datetime(2024, 11, 3, 1, 30, tzinfo=ny, fold=1),
    )
    timeline = EmotionTimeline("fold", (first, second))

    segments = segment_timeline_fixed_windows(timeline, HOUR, anchor)

    _assert_grid(timeline, HOUR, anchor, segments)
    assert [window.index for window, _ in segments] == [-fold, 1 - fold]


def test_nonexistent_spring_clock_uses_the_explicit_offset(ny):
    nominal = datetime(2024, 3, 10, 2, 15)
    stamps = (
        nominal.replace(tzinfo=ny, fold=1),  # explicit EDT offset -> 06:15 timezone.utc
        nominal.replace(tzinfo=timezone(-4 * HOUR)),
        nominal.replace(tzinfo=ny, fold=0),  # explicit EST offset -> 07:15 timezone.utc
        nominal.replace(tzinfo=timezone(-5 * HOUR)),
    )
    timeline = EmotionTimeline("imaginary", _events(*stamps))
    anchor = datetime(2024, 3, 10, tzinfo=ny)

    segments = segment_timeline_fixed_windows(timeline, HOUR, anchor)

    _assert_grid(timeline, HOUR, anchor, segments)
    assert [(window.index, len(part.events)) for window, part in segments] == [
        (1, 2),
        (2, 2),
    ]


@pytest.mark.parametrize("duration", [timedelta(days=1), timedelta(days=3)])
def test_long_windows_are_fixed_elapsed_durations(ny, duration):
    anchor = datetime(2024, 3, 9, 12, tzinfo=ny)
    boundary = datetime(2024, 3, 9, 17, tzinfo=timezone.utc) + duration
    timeline = EmotionTimeline(
        "days",
        _events(
            *(
                stamp.astimezone(ny)
                for stamp in (boundary - TICK, boundary, boundary + TICK)
            )
        ),
    )

    segments = segment_timeline_fixed_windows(timeline, duration, anchor)

    _assert_grid(timeline, duration, anchor, segments)
    assert [(window.index, len(part.events)) for window, part in segments] == [
        (0, 1),
        (1, 2),
    ]


def test_bucket_range_uses_all_events_when_utc_order_reverses(ny):
    anchor = FALL - HOUR
    first, second = _events(
        datetime(2024, 11, 3, 1, 15, tzinfo=ny, fold=1),
        datetime(2024, 11, 3, 1, 45, tzinfo=ny, fold=0),
    )
    timeline = EmotionTimeline("reversed", (first, second))
    duration = timedelta(minutes=30)

    segments = segment_timeline_fixed_windows(timeline, duration, anchor)

    _assert_grid(timeline, duration, anchor, segments)
    assert [window.index for window, _ in segments] == [1, 2]
    # With a single wider bucket the original native order is already valid.
    [(window, part)] = segment_timeline_fixed_windows(timeline, 2 * HOUR, anchor)
    assert window.index == 0
    assert _identities(part.events) == _identities(timeline.events)


def test_subsequence_order_can_require_repair_in_a_window(ny):
    anchor = FALL - HOUR
    events = _events(
        datetime(2024, 11, 3, 1, 15, tzinfo=ny, fold=1),
        datetime(2024, 11, 3, 1, 45, tzinfo=ny, fold=0),
        FALL,
    )
    timeline = EmotionTimeline("subsequence", events)

    segments = segment_timeline_fixed_windows(timeline, HOUR, anchor)

    _assert_grid(timeline, HOUR, anchor, segments)
    assert _identities(segments[1][1].events) == _identities((events[2], events[0]))


def test_utc_sort_can_break_native_order_even_in_repaired_buckets(ny):
    anchor = FALL - timedelta(minutes=20)  # 05:40 timezone.utc
    a, before, c, after, b = _events(
        datetime(2024, 11, 3, 1, 15, tzinfo=ny, fold=1),  # 06:15 timezone.utc
        datetime(2024, 11, 3, 1, 30, tzinfo=ny, fold=0),  # 05:30 timezone.utc
        datetime(2024, 11, 3, 5, 44, tzinfo=timezone.utc),
        datetime(2024, 11, 3, 1, 40, tzinfo=ny, fold=1),  # 06:40 timezone.utc
        datetime(2024, 11, 3, 1, 45, tzinfo=ny, fold=0),  # 05:45 timezone.utc
    )
    timeline = EmotionTimeline("native-order", (a, before, c, after, b))
    assert not _native_order((a, c, b))
    assert not _native_order(
        sorted((a, c, b), key=lambda event: _coordinate(event.timestamp))
    )

    segments = segment_timeline_fixed_windows(timeline, HOUR, anchor)

    _assert_grid(timeline, HOUR, anchor, segments)
    assert _identities(segments[1][1].events) == _identities((c, a, b))


@pytest.mark.parametrize(
    "stamp_zone, anchor_zone",
    [
        (None, timezone.utc),
        (timezone.utc, None),
        (timezone.utc, _NaiveOffset()),
        (_NaiveOffset(), timezone.utc),
    ],
)
def test_mixed_awareness_raises_type_error(stamp_zone, anchor_zone):
    stamp = datetime(2024, 1, 1)
    timeline = EmotionTimeline("mixed", _events(stamp.replace(tzinfo=stamp_zone)))
    with pytest.raises(TypeError):
        segment_timeline_fixed_windows(
            timeline, HOUR, stamp.replace(tzinfo=anchor_zone)
        )


def test_none_offset_is_naive_and_keeps_wall_clock():
    anchor = datetime(2024, 1, 1, tzinfo=_NaiveOffset())
    timeline = EmotionTimeline("naive-offset", _events(datetime(2024, 1, 1, 1)))
    _assert_grid(
        timeline, HOUR, anchor, segment_timeline_fixed_windows(timeline, HOUR, anchor)
    )


def test_fixed_window_validates_argument_types():
    timeline = EmotionTimeline("empty")
    for args in ((None, HOUR), (timeline, 1), (timeline, HOUR, "2024-01-01")):
        with pytest.raises(TypeError):
            segment_timeline_fixed_windows(*args)


@pytest.mark.parametrize("zone", [None, timezone.utc], ids=["naive", "utc"])
def test_representable_exact_window_and_overflow(zone):
    maximum = datetime.max.replace(tzinfo=zone)
    minimum = datetime.min.replace(tzinfo=zone)
    almost_max = maximum - TICK
    timeline = EmotionTimeline("extreme", _events(almost_max))
    [(window, part)] = segment_timeline_fixed_windows(timeline, TICK, minimum)
    assert window.end_time == maximum and window.duration() == TICK
    assert _identities(part.events) == _identities(timeline.events)

    with pytest.raises(OverflowError):
        segment_timeline_fixed_windows(
            EmotionTimeline("max", _events(maximum)), TICK, minimum
        )
    with pytest.raises(OverflowError):
        segment_timeline_fixed_windows(
            EmotionTimeline("min", _events(minimum)), 2 * TICK, minimum + TICK
        )


def _seeded_cases(ny):
    """Retain both seeded input families with one assertion path."""
    rng = Random(412)
    zones = (
        timezone.utc,
        ny,
        ZoneInfo.no_cache(ny.key),
        _zone("Australia/Lord_Howe"),
        timezone(timedelta(hours=5, minutes=30)),
        timezone(-4 * HOUR),
    )
    for location in (SPRING, FALL, datetime(2024, 10, 5, 15, 30, tzinfo=timezone.utc)):
        for duration in (
            TICK,
            timedelta(milliseconds=137),
            timedelta(minutes=30),
            HOUR,
            timedelta(days=1),
        ):
            instants = [
                location + i * duration + jitter
                for i in range(-5, 6)
                for jitter in (-TICK, timedelta(), TICK)
            ]
            for _ in range(16):
                # Keep the baseline grid bounded even when its wall-time math
                # disagrees with elapsed time by an hour.
                anchor_zones = (
                    (timezone.utc, zones[-2])
                    if duration < timedelta(seconds=1)
                    else zones
                )
                anchor = location.astimezone(rng.choice(anchor_zones))
                candidates = _events(
                    *(stamp.astimezone(rng.choice(zones)) for stamp in instants)
                )
                events = [rng.choice(candidates)]
                for _ in range(12):
                    allowed = [
                        event
                        for event in candidates
                        if not events[-1].timestamp > event.timestamp
                    ]
                    events.append(rng.choice(allowed))
                timeline = EmotionTimeline("seeded", tuple(events))
                yield timeline, duration, anchor, anchor


@pytest.mark.parametrize(
    "anchor_iso, stamp_iso, index, awareness",
    [
        pytest.param(
            "2024-01-01T23:30", "2024-01-01T23:45", 0, (False, True), id="end-aware"
        ),
        pytest.param(
            "2024-01-01T23:30", "2024-01-03T00:15", 24, (True, False), id="start-aware"
        ),
        pytest.param(
            "2024-01-01T23:30", "2024-01-02T01:45", 2, (True, True), id="both-aware"
        ),
        pytest.param(
            "2024-01-03T00:30", "2024-01-03T00:15", -1, (True, False), id="neg-start"
        ),
        pytest.param(
            "2024-01-03T00:30", "2024-01-02T22:45", -2, (True, True), id="neg-both"
        ),
        pytest.param(
            "2024-01-03T00:30", "2024-01-01T23:45", -25, (False, True), id="neg-end"
        ),
    ],
)
def test_naive_anchor_rejects_aware_generated_boundaries(
    anchor_iso, stamp_iso, index, awareness
):
    anchor = datetime.fromisoformat(anchor_iso).replace(tzinfo=_PartiallyAwareOffset())
    stamp = datetime.fromisoformat(stamp_iso)
    assert anchor.utcoffset() is None and stamp.utcoffset() is None
    start = anchor + index * HOUR
    end = start + HOUR
    assert start.replace(tzinfo=None) <= stamp < end.replace(tzinfo=None)
    assert (start.utcoffset() is not None, end.utcoffset() is not None) == awareness
    timeline = EmotionTimeline("partial-offset", _events(stamp))

    with pytest.raises(TypeError, match="Naive window boundaries must remain naive"):
        segment_timeline_fixed_windows(timeline, HOUR, anchor)


def test_default_naive_anchor_rejects_aware_end_boundary():
    anchor = datetime(2024, 1, 1, 23, 30, tzinfo=_PartiallyAwareOffset())
    stamp = datetime(2024, 1, 1, 23, 45)
    timeline = EmotionTimeline("default-partial-offset", _events(anchor, stamp))
    assert anchor.utcoffset() is None
    assert (anchor + HOUR).utcoffset() == HOUR

    with pytest.raises(TypeError, match="Naive window boundaries must remain naive"):
        segment_timeline_fixed_windows(timeline, HOUR)


def test_naive_anchor_rejects_aware_boundaries_in_empty_windows():
    anchor = datetime(2024, 1, 1, 22, tzinfo=_PartiallyAwareOffset())
    last = datetime(2024, 1, 3, 1)
    timeline = EmotionTimeline("empty-partial-offset", _events(anchor, last))
    # Both occupied windows are naive; an intervening empty window is not.
    assert anchor.utcoffset() is None
    assert (anchor + HOUR).utcoffset() is None
    assert (anchor + 2 * HOUR).utcoffset() == HOUR
    assert last.replace(tzinfo=anchor.tzinfo).utcoffset() is None
    assert (last + HOUR).replace(tzinfo=anchor.tzinfo).utcoffset() is None

    with pytest.raises(TypeError, match="Naive window boundaries must remain naive"):
        segment_timeline_fixed_windows(timeline, HOUR, anchor)


@pytest.mark.parametrize("zone_factory", [_NaiveOffset, _PartiallyAwareOffset])
@pytest.mark.parametrize("default_anchor", [False, True])
def test_custom_naive_offset_preserves_valid_windows(zone_factory, default_anchor):
    anchor = datetime(2024, 1, 1, 10, tzinfo=zone_factory())
    timeline = EmotionTimeline(
        "valid-naive-offset", _events(anchor, datetime(2024, 1, 1, 12, 15))
    )
    segments = segment_timeline_fixed_windows(
        timeline, HOUR, None if default_anchor else anchor
    )

    _assert_grid(timeline, HOUR, anchor, segments)
    assert [len(part.events) for _, part in segments] == [1, 0, 1]
    assert all(
        window.start_time.utcoffset() is None and window.end_time.utcoffset() is None
        for window, _ in segments
    )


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
    anchor = datetime(2024, 11, 3, 5, 40, tzinfo=timezone.utc)
    expected = {-1: (0,), 0: (3, 4, 1), 1: (2,)}
    segments = segment_timeline_fixed_windows(timeline, HOUR, anchor)
    _assert_grid(timeline, HOUR, anchor, segments)
    assert {w.index: _identities(s.events) for w, s in segments} == {
        i: _identities(tuple(timeline.events[j] for j in positions))
        for i, positions in expected.items()
    }
    repeated = segment_timeline_fixed_windows(timeline, HOUR, anchor)
    assert [_identities(s.events) for _, s in repeated] == [
        _identities(s.events) for _, s in segments
    ]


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
    _assert_grid(timeline, width, timeline.events[0].timestamp, segments)
    assert [(w.index, _identities(s.events)) for w, s in segments] == [
        (-1, _identities(timeline.events[1:])),
        (0, _identities(timeline.events[:1])),
    ]


@pytest.mark.parametrize(
    ("instant", "index"),
    [
        (datetime(2024, 3, 10, 6, 30, tzinfo=timezone.utc), -2),
        (datetime(2024, 3, 10, 7, tzinfo=timezone.utc) - MICROSECOND, -2),
        (datetime(2024, 3, 10, 7, tzinfo=timezone.utc), -1),
        (datetime(2024, 3, 10, 7, tzinfo=timezone.utc) + MICROSECOND, -1),
        (datetime(2024, 3, 10, 7, 30, tzinfo=timezone.utc), -1),
    ],
)
def test_negative_index_spring_forward_is_representation_independent(instant, index):
    ny = ZoneInfo("America/New_York")
    anchor = datetime(2024, 3, 10, 4, tzinfo=ny)
    for stamp in (instant, instant.astimezone(ny)):
        timeline = _timeline([stamp])
        segments = segment_timeline_fixed_windows(timeline, HOUR, anchor)
        _assert_grid(timeline, HOUR, anchor, segments)
        assert segments[0][0].index == index


@pytest.mark.parametrize(
    ("stamp", "width", "safe_anchor"),
    [
        (
            datetime.min.replace(tzinfo=timezone(timedelta(hours=5, minutes=30))),
            MICROSECOND,
            datetime(1, 1, 2, tzinfo=timezone.utc),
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
            datetime(9999, 12, 30, tzinfo=timezone.utc),
        ),
    ],
    ids=["utc-underflow", "utc-overflow"],
)
@pytest.mark.parametrize("explicit_anchor", [False, True])
def test_unrepresentable_utc_coordinate_raises(
    stamp, width, safe_anchor, explicit_anchor
):
    # A timezone.utc-boundary API cannot represent an instant outside datetime's timezone.utc range.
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
    _assert_grid(timeline, HOUR, anchor, segments)
    assert segments[0][0].index == 0
    actual_iso = segments[0][0].start_time.isoformat()
    expected_iso = anchor.astimezone(timezone.utc).isoformat()
    assert actual_iso == expected_iso


def test_reported_spring_forward_regression():
    ny = ZoneInfo("America/New_York")
    anchor = datetime(2024, 3, 10, tzinfo=ny)
    instant = datetime(2024, 3, 10, 7, 30, tzinfo=timezone.utc)
    for stamp in (instant, instant.astimezone(ny)):
        timeline = _timeline([stamp])
        segments = segment_timeline_fixed_windows(timeline, HOUR, anchor)
        _assert_grid(timeline, HOUR, anchor, segments)
        assert segments[0][0].index == 2


def _mixed_seeded_cases():
    rng = Random(412)
    ny = ZoneInfo("America/New_York")
    ny_distinct = ZoneInfo.no_cache(ny.key)
    lord_howe = ZoneInfo("Australia/Lord_Howe")
    zones = [timezone.utc, ny, ny_distinct, lord_howe, timezone(timedelta(minutes=330))]
    centers = [
        datetime(2024, 3, 10, 7, tzinfo=timezone.utc),
        datetime(2024, 11, 3, 6, tzinfo=timezone.utc),
        datetime(2024, 4, 6, 15, tzinfo=timezone.utc),
        datetime(2024, 10, 5, 15, 30, tzinfo=timezone.utc),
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
        yield timeline, width, anchor if explicit else None, anchor


def test_seeded_elapsed_grid_matches_independent_interval_reference(ny):
    cases = 0
    for timeline, width, passed_anchor, oracle_anchor in chain(
        _seeded_cases(ny), _mixed_seeded_cases()
    ):
        cases += 1
        segments = segment_timeline_fixed_windows(timeline, width, passed_anchor)
        _assert_grid(timeline, width, oracle_anchor, segments)
        repeated = segment_timeline_fixed_windows(timeline, width, passed_anchor)
        assert [_identities(s.events) for _, s in repeated] == [
            _identities(s.events) for _, s in segments
        ]
    assert cases == 3 * 5 * 16 + 600


@pytest.mark.parametrize(
    "transition,anchor",
    [
        (
            datetime(2024, 10, 5, 15, 30, tzinfo=timezone.utc),
            datetime(2024, 10, 5, 15, tzinfo=timezone.utc),
        ),
        (
            datetime(2024, 4, 6, 15, tzinfo=timezone.utc),
            datetime(2024, 4, 6, 14, 30, tzinfo=timezone.utc),
        ),
    ],
    ids=["spring-forward", "fall-back"],
)
def test_lord_howe_transition_boundaries(transition, anchor):
    zone = _zone("Australia/Lord_Howe")
    anchor = anchor.astimezone(zone)
    for local in (False, True):
        stamps = [transition - TICK, transition, transition + TICK]
        if local:
            stamps = sorted(stamp.astimezone(zone) for stamp in stamps)
        timeline = _timeline(stamps)
        segments = segment_timeline_fixed_windows(
            timeline, timedelta(minutes=30), anchor
        )
        _assert_grid(timeline, timedelta(minutes=30), anchor, segments)
        assert [w.index for w, _ in segments] == [0, 1]


def test_time_window_invariants_and_helpers():
    end = ANCHOR + HOUR
    window = TimeWindow(start_time=ANCHOR, end_time=end, index=2)

    assert window.duration() == HOUR
    assert window.contains(ANCHOR)
    assert window.contains(end - MICROSECOND)
    assert not window.contains(ANCHOR - MICROSECOND)
    assert not window.contains(end)
    assert "idx=2" in repr(window)
    assert TimeWindow.__doc__ is not None

    with pytest.raises(ValueError, match="end_time must be after start_time"):
        TimeWindow(start_time=ANCHOR, end_time=ANCHOR)

    with pytest.raises(ValueError, match="end_time must be after start_time"):
        TimeWindow(start_time=end, end_time=ANCHOR)


def test_gap_segmentation_validates_arguments():
    timeline = EmotionTimeline("gap-test")

    with pytest.raises(TypeError, match="timeline must be an EmotionTimeline"):
        segment_timeline_by_gaps("not-a-timeline", HOUR)

    with pytest.raises(TypeError, match="gap_threshold must be a timedelta"):
        segment_timeline_by_gaps(timeline, 60)

    for non_positive in (timedelta(0), -MICROSECOND):
        with pytest.raises(ValueError, match="gap_threshold must be positive"):
            segment_timeline_by_gaps(timeline, non_positive)


def test_gap_segmentation_empty_and_single_event():
    assert segment_timeline_by_gaps(EmotionTimeline("empty"), HOUR) == []

    event = EmotionEvent(ANCHOR, "positive")
    timeline = EmotionTimeline("single", (event,))
    segments = segment_timeline_by_gaps(timeline, HOUR)

    assert len(segments) == 1
    window, segment = segments[0]
    assert window.index == 0
    assert window.start_time == ANCHOR
    assert window.end_time == ANCHOR + MICROSECOND
    assert segment.events == (event,)
    _assert_preserves_events(timeline, segments)


def test_gap_segmentation_exact_threshold_does_not_split():
    threshold = timedelta(minutes=10)
    events = (
        EmotionEvent(ANCHOR, "positive"),
        EmotionEvent(ANCHOR + threshold, "neutral"),
        EmotionEvent(ANCHOR + 2 * threshold, "negative"),
    )
    timeline = EmotionTimeline("boundary", events)

    segments = segment_timeline_by_gaps(timeline, threshold)

    assert len(segments) == 1
    window, segment = segments[0]
    assert window.index == 0
    assert window.start_time == events[0].timestamp
    assert window.end_time == events[-1].timestamp + MICROSECOND
    assert segment.events == events
    _assert_preserves_events(timeline, segments)


def test_gap_segmentation_assigns_sequential_indices_and_non_overlapping_subsecond_windows():
    threshold = timedelta(milliseconds=200)
    events = (
        EmotionEvent(ANCHOR, "positive"),
        EmotionEvent(ANCHOR + timedelta(milliseconds=100), "positive"),
        EmotionEvent(ANCHOR + timedelta(milliseconds=500), "negative"),
        EmotionEvent(ANCHOR + timedelta(milliseconds=600), "neutral"),
        EmotionEvent(ANCHOR + timedelta(milliseconds=900), "positive"),
    )
    timeline = EmotionTimeline("subsecond", events)

    segments = segment_timeline_by_gaps(timeline, threshold)

    assert [window.index for window, _ in segments] == [0, 1, 2]
    assert [segment.events for _, segment in segments] == [
        events[:2],
        events[2:4],
        events[4:],
    ]
    for (prev_window, _), (next_window, _) in pairwise(segments):
        assert prev_window.end_time <= next_window.start_time
    _assert_preserves_events(timeline, segments)



@pytest.mark.parametrize("tz", [timezone.utc, ZoneInfo("America/Anchorage")], ids=["utc", "local"])
@pytest.mark.parametrize(
    "start, elapsed_hours, segment_count",
    [
        (datetime(2026, 1, 15, 21, tzinfo=timezone.utc), 24.5, 2),
        (datetime(2026, 3, 7, 21, tzinfo=timezone.utc), 23.5, 1),  # clocks go forward
        (datetime(2026, 10, 31, 20, tzinfo=timezone.utc), 24.5, 2),  # clocks go back
    ],
    ids=["normal", "spring", "autumn"],
)
def test_gap_segmentation_uses_elapsed_time(tz, start, elapsed_hours, segment_count):
    end = start + timedelta(hours=elapsed_hours)
    events = tuple(EmotionEvent(time.astimezone(tz), "positive") for time in (start, end))
    timeline = EmotionTimeline("clock-change", events)

    segments = segment_timeline_by_gaps(timeline, timedelta(hours=24))

    assert len(segments) == segment_count
    _assert_preserves_events(timeline, segments)


def test_gap_segmentation_does_not_convert_naive_timestamps():
    start = datetime.min  # cannot be converted to UTC
    events = tuple(
        EmotionEvent(start + timedelta(hours=hours), "positive") for hours in (0, 24, 48.5)
    )
    timeline = EmotionTimeline("naive", events)

    segments = segment_timeline_by_gaps(timeline, timedelta(hours=24))

    assert [segment.events for _, segment in segments] == [events[:2], events[2:]]
