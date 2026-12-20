from collections import Counter
from datetime import UTC, datetime, timedelta, timezone, tzinfo
from itertools import pairwise
from random import Random
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import pytest

from dreams_app.core.graph.emotion_proximity import (
    compare_timelines_distance,
    segment_timeline_into_windows,
)
from dreams_app.core.graph.emotion_segmentation import (
    align_timelines_to_windows,
    segment_timeline_fixed_windows,
)
from dreams_app.core.graph.emotion_timeline import EmotionEvent, EmotionTimeline

HOUR = timedelta(hours=1)
TICK = timedelta(microseconds=1)
SPRING = datetime(2024, 3, 10, 7, tzinfo=UTC)
FALL = datetime(2024, 11, 3, 6, tzinfo=UTC)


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
    return stamp.astimezone(UTC) if stamp.utcoffset() is not None else stamp


def _native_order(events):
    return all(
        not (left.timestamp > right.timestamp) for left, right in pairwise(events)
    )


def _assert_grid(timeline, duration, anchor, segments, *, extent=12):
    # Build the oracle by stepping the UTC/naive grid and comparing membership.
    coordinate = _coordinate(anchor)
    start = coordinate
    for _ in range(extent):
        start -= duration

    reference = []
    for index in range(-extent, extent):
        end = start + duration
        members = tuple(
            event
            for event in timeline.events
            if start <= _coordinate(event.timestamp) < end
        )
        reference.append((index, start, end, members))
        start = end

    occupied = [position for position, row in enumerate(reference) if row[3]]
    expected = []
    if occupied:
        first, stop = occupied[0], occupied[-1] + 1
        expected = reference[first:stop]
    assert len(segments) == len(expected)
    assert Counter(
        id(event) for _, segment in segments for event in segment.events
    ) == Counter(_identities(timeline.events))

    for (window, segment), (index, start, end, members) in zip(segments, expected):
        assert (window.index, window.start_time, window.end_time) == (index, start, end)
        assert window.start_time.tzinfo is coordinate.tzinfo
        assert window.end_time.tzinfo is coordinate.tzinfo
        assert window.duration() == duration
        assert window.contains(start) and not window.contains(end)
        assert all(window.contains(event.timestamp) for event in segment.events)
        assert Counter(_identities(segment.events)) == Counter(_identities(members))
        assert segment.subject_id == timeline.subject_id
        assert _native_order(segment.events)
        if _native_order(members):
            assert _identities(segment.events) == _identities(members)

    assert all(
        left[0].end_time == right[0].start_time for left, right in pairwise(segments)
    )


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
    snapshots = [
        (
            id(e.timestamp),
            e.timestamp.isoformat(),
            e.timestamp.fold,
            e.emotion_label,
            e.score,
            e.source_id,
            id(e.metadata),
            e.metadata.copy(),
        )
        for e in events
    ]

    segments = segment_timeline_fixed_windows(
        timeline, duration, None if default_anchor else midnight
    )

    _assert_grid(timeline, duration, midnight, segments)
    assert [window.index for window, part in segments if part.events] == [0, 4, 6]
    assert timeline.events is events
    assert [
        (
            id(e.timestamp),
            e.timestamp.isoformat(),
            e.timestamp.fold,
            e.emotion_label,
            e.score,
            e.source_id,
            id(e.metadata),
            e.metadata,
        )
        for e in events
    ] == snapshots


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
        for zone in (ny, UTC, another_ny):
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
        nominal.replace(tzinfo=ny, fold=1),  # explicit EDT offset -> 06:15 UTC
        nominal.replace(tzinfo=timezone(-4 * HOUR)),
        nominal.replace(tzinfo=ny, fold=0),  # explicit EST offset -> 07:15 UTC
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


def test_half_hour_transition_on_lord_howe():
    zone = _zone("Australia/Lord_Howe")
    anchor = datetime(2024, 10, 6, tzinfo=zone)
    stamp = datetime(2024, 10, 5, 15, 45, tzinfo=UTC)
    timeline = EmotionTimeline("lord-howe", _events(stamp))
    duration = timedelta(minutes=30)

    segments = segment_timeline_fixed_windows(timeline, duration, anchor)

    _assert_grid(timeline, duration, anchor, segments)
    assert segments[0][0].index == 4


@pytest.mark.parametrize("duration", [timedelta(days=1), timedelta(days=3)])
def test_long_windows_are_fixed_elapsed_durations(ny, duration):
    anchor = datetime(2024, 3, 9, 12, tzinfo=ny)
    boundary = datetime(2024, 3, 9, 17, tzinfo=UTC) + duration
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
    anchor = FALL - timedelta(minutes=20)  # 05:40 UTC
    a, before, c, after, b = _events(
        datetime(2024, 11, 3, 1, 15, tzinfo=ny, fold=1),  # 06:15 UTC
        datetime(2024, 11, 3, 1, 30, tzinfo=ny, fold=0),  # 05:30 UTC
        datetime(2024, 11, 3, 5, 44, tzinfo=UTC),
        datetime(2024, 11, 3, 1, 40, tzinfo=ny, fold=1),  # 06:40 UTC
        datetime(2024, 11, 3, 1, 45, tzinfo=ny, fold=0),  # 05:45 UTC
    )
    timeline = EmotionTimeline("native-order", (a, before, c, after, b))
    assert not _native_order((a, c, b))
    assert not _native_order(
        sorted((a, c, b), key=lambda event: _coordinate(event.timestamp))
    )

    segments = segment_timeline_fixed_windows(timeline, HOUR, anchor)

    _assert_grid(timeline, HOUR, anchor, segments)
    assert _identities(segments[1][1].events) == _identities((c, a, b))


class _NaiveOffset(tzinfo):
    def utcoffset(self, stamp):
        return None


@pytest.mark.parametrize(
    "stamp_zone, anchor_zone",
    [(None, UTC), (UTC, None), (UTC, _NaiveOffset()), (_NaiveOffset(), UTC)],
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


@pytest.mark.parametrize("zone", [None, UTC], ids=["naive", "utc"])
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


def test_sparse_distance_and_alignment_agree_when_grid_is_already_elapsed():
    timeline = EmotionTimeline("offset", _events(SPRING - HOUR, SPRING + HOUR))
    other = EmotionTimeline("other", _events(SPRING - HOUR))
    dense = segment_timeline_fixed_windows(timeline, HOUR, SPRING)
    sparse = segment_timeline_into_windows(timeline, HOUR, SPRING)
    aligned = align_timelines_to_windows([timeline], [window for window, _ in dense])

    assert [window.index for window, _ in dense] == [-1, 0, 1]
    assert {
        window.index: _identities(part.events) for window, part in dense if part.events
    } == {index: _identities(events) for index, events in sparse.items()}
    assert all(
        _identities(part.events) == _identities(aligned[window.index][0].events)
        for window, part in dense
    )
    assert (
        compare_timelines_distance(timeline, other, HOUR, SPRING)["matched_windows"]
        == 1
    )


def test_seeded_stepped_reference_across_timezones(ny):
    rng = Random(412)
    zones = (
        UTC,
        ny,
        ZoneInfo.no_cache(ny.key),
        _zone("Australia/Lord_Howe"),
        timezone(timedelta(hours=5, minutes=30)),
        timezone(-4 * HOUR),
    )
    for location in (SPRING, FALL, datetime(2024, 10, 5, 15, 30, tzinfo=UTC)):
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
                    (UTC, zones[-2]) if duration < timedelta(seconds=1) else zones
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
                segments = segment_timeline_fixed_windows(timeline, duration, anchor)
                rerun = segment_timeline_fixed_windows(timeline, duration, anchor)

                _assert_grid(timeline, duration, anchor, segments)
                assert [_identities(part.events) for _, part in segments] == [
                    _identities(part.events) for _, part in rerun
                ]


class _PartiallyAwareOffset(tzinfo):
    """Return a known offset only on the second day of the month."""

    def utcoffset(self, stamp):
        return HOUR if stamp is not None and stamp.day == 2 else None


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
