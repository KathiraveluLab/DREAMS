# tests/test_time_aware_proximity.py

"""
Tests for time-aware proximity and comparison layer.

Covers:
- Empty timelines
- Single-event timelines
- Unequal lengths
- Sparse timelines
- Deterministic output
"""

import pytest
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from dreams_app.core.graph.emotion_timeline import EmotionTimeline, EmotionEvent
from dreams_app.core.graph.time_aware_proximity import (
    align_timelines_by_window,
    temporal_distance,
    proximity_matrix,
)


# Fixtures

@pytest.fixture
def base_time() -> datetime:
    return datetime(2024, 1, 1, 12, 0, 0)


@pytest.fixture
def empty_timeline() -> EmotionTimeline:
    return EmotionTimeline(subject_id="empty", events=())


@pytest.fixture
def single_event_timeline(base_time: datetime) -> EmotionTimeline:
    event = EmotionEvent(timestamp=base_time, emotion_label="neutral")
    return EmotionTimeline(subject_id="single", events=(event,))


@pytest.fixture
def multi_event_timeline(base_time: datetime) -> EmotionTimeline:
    events = (
        EmotionEvent(timestamp=base_time, emotion_label="positive"),
        EmotionEvent(timestamp=base_time + timedelta(hours=1), emotion_label="neutral"),
        EmotionEvent(timestamp=base_time + timedelta(hours=2), emotion_label="negative"),
    )
    return EmotionTimeline(subject_id="multi", events=events)


@pytest.fixture
def sparse_timeline(base_time: datetime) -> EmotionTimeline:
    events = (
        EmotionEvent(timestamp=base_time, emotion_label="positive"),
        EmotionEvent(timestamp=base_time + timedelta(hours=5), emotion_label="negative"),
    )
    return EmotionTimeline(subject_id="sparse", events=events)


@pytest.fixture
def dense_timeline(base_time: datetime) -> EmotionTimeline:
    events = tuple(
        EmotionEvent(
            timestamp=base_time + timedelta(minutes=30 * i),
            emotion_label="neutral"
        )
        for i in range(6)
    )
    return EmotionTimeline(subject_id="dense", events=events)


@pytest.fixture
def new_york():
    try:
        return ZoneInfo("America/New_York")
    except ZoneInfoNotFoundError:
        pytest.skip("IANA time zone data is unavailable")


# Tests for align_timelines_by_window

class TestAlignTimelinesByWindow:
    
    def test_empty_timelines_tuple(self):
        result = align_timelines_by_window(
            timelines=(),
            window=timedelta(hours=1),
            anchor="start"
        )
        assert result == {}
    
    def test_all_empty_timelines(self, empty_timeline: EmotionTimeline):
        result = align_timelines_by_window(
            timelines=(empty_timeline, empty_timeline),
            window=timedelta(hours=1),
            anchor="start"
        )
        assert result == {}
    
    def test_single_timeline_single_event(
        self,
        single_event_timeline: EmotionTimeline
    ):
        result = align_timelines_by_window(
            timelines=(single_event_timeline,),
            window=timedelta(hours=1),
            anchor="start"
        )
        assert len(result) >= 1
        assert result[0][0] is not None
        assert result[0][0].emotion_label == "neutral"
    
    def test_multiple_timelines_alignment(
        self,
        base_time: datetime,
        multi_event_timeline: EmotionTimeline
    ):
        events2 = (
            EmotionEvent(timestamp=base_time + timedelta(minutes=30), emotion_label="neutral"),
            EmotionEvent(timestamp=base_time + timedelta(hours=1, minutes=30), emotion_label="positive"),
        )
        timeline2 = EmotionTimeline(subject_id="other", events=events2)
        
        result = align_timelines_by_window(
            timelines=(multi_event_timeline, timeline2),
            window=timedelta(hours=1),
            anchor="start"
        )
        
        assert len(result) >= 1
        for window_idx, events in result.items():
            assert len(events) == 2
    
    def test_anchor_start(
        self,
        base_time: datetime,
        multi_event_timeline: EmotionTimeline
    ):
        result = align_timelines_by_window(
            timelines=(multi_event_timeline,),
            window=timedelta(hours=1),
            anchor="start"
        )
        
        assert 0 in result
        assert result[0][0] is not None
    
    def test_anchor_end(
        self,
        base_time: datetime,
        multi_event_timeline: EmotionTimeline
    ):
        result = align_timelines_by_window(
            timelines=(multi_event_timeline,),
            window=timedelta(hours=1),
            anchor="end"
        )
        
        assert len(result) >= 1
    
    def test_anchor_explicit(
        self,
        base_time: datetime,
        multi_event_timeline: EmotionTimeline
    ):
        result = align_timelines_by_window(
            timelines=(multi_event_timeline,),
            window=timedelta(hours=1),
            anchor="explicit",
            anchor_time=base_time - timedelta(hours=1)
        )
        
        assert len(result) >= 1
    
    def test_explicit_anchor_keeps_events_before_anchor(
        self,
        base_time: datetime,
        multi_event_timeline: EmotionTimeline
    ):
        result = align_timelines_by_window(
            timelines=(multi_event_timeline,),
            window=timedelta(hours=1),
            anchor="explicit",
            anchor_time=base_time + timedelta(hours=10)
        )

        kept = [e for events in result.values() for e in events if e is not None]
        assert kept == [
            multi_event_timeline.events[0],
            multi_event_timeline.events[1],
            multi_event_timeline.events[2],
        ]
        assert min(result) < 0
        assert 0 in result

    def test_explicit_anchor_later_than_events_distance(
        self,
        base_time: datetime,
        multi_event_timeline: EmotionTimeline,
        sparse_timeline: EmotionTimeline
    ):
        anchor_time = base_time + timedelta(days=30)
        window = timedelta(hours=1)

        explicit = temporal_distance(
            multi_event_timeline, sparse_timeline, window,
            anchor="explicit", anchor_time=anchor_time
        )

        assert explicit == temporal_distance(
            multi_event_timeline, sparse_timeline, window, anchor="start"
        )
        assert explicit > 0.0

    def test_explicit_anchor_requires_time(
        self,
        multi_event_timeline: EmotionTimeline
    ):
        with pytest.raises(ValueError, match="anchor_time required"):
            align_timelines_by_window(
                timelines=(multi_event_timeline,),
                window=timedelta(hours=1),
                anchor="explicit",
                anchor_time=None
            )
    
    def test_invalid_window(self, multi_event_timeline: EmotionTimeline):
        with pytest.raises(ValueError, match="positive timedelta"):
            align_timelines_by_window(
                timelines=(multi_event_timeline,),
                window=timedelta(0),
                anchor="start"
            )
    
    def test_deterministic_output(
        self,
        multi_event_timeline: EmotionTimeline,
        sparse_timeline: EmotionTimeline
    ):
        result1 = align_timelines_by_window(
            timelines=(multi_event_timeline, sparse_timeline),
            window=timedelta(hours=1),
            anchor="start"
        )
        result2 = align_timelines_by_window(
            timelines=(multi_event_timeline, sparse_timeline),
            window=timedelta(hours=1),
            anchor="start"
        )
        
        assert result1 == result2
    
    def test_sparse_timeline_has_none_values(
        self,
        sparse_timeline: EmotionTimeline
    ):
        result = align_timelines_by_window(
            timelines=(sparse_timeline,),
            window=timedelta(hours=1),
            anchor="start"
        )
        
        none_count = sum(1 for events in result.values() if events[0] is None)
        assert none_count > 0
    
    def test_at_most_one_event_per_window(
        self,
        dense_timeline: EmotionTimeline
    ):
        result = align_timelines_by_window(
            timelines=(dense_timeline,),
            window=timedelta(hours=1),
            anchor="start"
        )
        
        for window_idx, events in result.items():
            assert len(events) == 1


# Tests for temporal_distance

class TestTemporalDistance:
    
    def test_both_empty(self, empty_timeline: EmotionTimeline):
        dist = temporal_distance(
            empty_timeline,
            empty_timeline,
            window=timedelta(hours=1)
        )
        assert dist == 0.0
    
    @pytest.mark.parametrize(
        "minutes,width,anchor,anchor_minute,occupied",
        [
            pytest.param((10, 30, 50), 60, "start", None, (0,), id="same-window"),
            pytest.param((10, 70, 130), 60, "start", None, (0, 1, 2), id="separate-boundaries"),
            pytest.param((10, 30, 50), 30, "start", None, (0, 1), id="30-minute"),
            pytest.param((10, 30, 50), 15, "start", None, (0, 1, 2), id="15-minute"),
            pytest.param((10, 30, 50), 60, "end", None, (0, 1), id="end-anchor"),
            pytest.param((10, 30, 50), 60, "explicit", 40, (-1, 0), id="straddling-anchor"),
            pytest.param((10, 30, 50), 60, "explicit", 130, (-2,), id="before-anchor"),
        ],
    )
    def test_one_empty_one_non_empty(
        self, base_time, empty_timeline, minutes, width, anchor, anchor_minute, occupied
    ):
        timeline = EmotionTimeline("dense", tuple(
            EmotionEvent(base_time + timedelta(minutes=minute), "neutral")
            for minute in minutes
        ))
        window = timedelta(minutes=width)
        anchor_time = (
            base_time + timedelta(minutes=anchor_minute) if anchor_minute is not None else None
        )
        aligned = align_timelines_by_window((timeline, empty_timeline), window, anchor, anchor_time)
        assert tuple(index for index, (event, _) in aligned.items() if event is not None) == occupied
        forward = temporal_distance(timeline, empty_timeline, window, anchor, anchor_time)
        reverse = temporal_distance(empty_timeline, timeline, window, anchor, anchor_time)
        assert isinstance(forward, float)
        assert forward == reverse == float(len(occupied))

    @pytest.mark.parametrize("offset_hours", [0, 5], ids=["duplicate", "equivalent-offset"])
    def test_one_empty_with_simultaneous_events(self, base_time, empty_timeline, offset_hours):
        utc = base_time.replace(tzinfo=timezone.utc)
        equivalent = utc.astimezone(timezone(timedelta(hours=offset_hours)))
        timeline = EmotionTimeline("simultaneous", tuple(
            EmotionEvent(timestamp, "neutral") for timestamp in (utc, equivalent, utc)
        ))
        assert temporal_distance(timeline, empty_timeline, timedelta(hours=1)) == 1.0

    def test_one_empty_with_fractional_second_boundaries(self, base_time, empty_timeline):
        timeline = EmotionTimeline("fractional", tuple(
            EmotionEvent(base_time + timedelta(milliseconds=offset), "neutral")
            for offset in (0, 200, 299, 300)
        ))
        window = timedelta(milliseconds=100)
        aligned = align_timelines_by_window((timeline, empty_timeline), window, "start")
        assert tuple(index for index, (event, _) in aligned.items() if event is not None) == (0, 2, 3)
        assert temporal_distance(timeline, empty_timeline, window) == 3.0

    @pytest.mark.parametrize(
        "window,anchor,message",
        [
            pytest.param(timedelta(0), "start", "positive timedelta", id="zero-window"),
            pytest.param(timedelta(hours=-1), "start", "positive timedelta", id="negative-window"),
            pytest.param(timedelta(hours=1), "explicit", "anchor_time required", id="missing-anchor"),
        ],
    )
    def test_mixed_empty_validation(
        self, empty_timeline, single_event_timeline, window, anchor, message
    ):
        with pytest.raises(ValueError, match=message):
            temporal_distance(empty_timeline, single_event_timeline, window, anchor)

    @pytest.mark.parametrize("anchor", ["start", "end", "explicit"])
    def test_one_empty_with_sparse_large_span(self, base_time, empty_timeline, anchor, monkeypatch):
        def reject_dense_alignment(*args, **kwargs):
            pytest.fail("Mixed-empty distance materialized the alignment")

        monkeypatch.setattr(
            "dreams_app.core.graph.time_aware_proximity.align_timelines_by_window",
            reject_dense_alignment,
        )
        timeline = EmotionTimeline("sparse", tuple(
            EmotionEvent(base_time + offset, "neutral")
            for offset in (timedelta(0), timedelta(milliseconds=500), timedelta(days=7))
        ))
        anchor_time = base_time + timedelta(days=8) if anchor == "explicit" else None
        assert temporal_distance(timeline, empty_timeline, timedelta(seconds=1), anchor, anchor_time) == 2.0

    @pytest.mark.parametrize(
        "anchor,occupied",
        [("start", (0, 1, 5)), ("end", (0, 1, 3, 8)), ("explicit", (3, 4, 6, 11))],
    )
    def test_one_empty_across_spring_forward(self, empty_timeline, new_york, anchor, occupied):
        timestamps = (
            datetime(2024, 3, 10, 6, 45, tzinfo=timezone.utc),
            datetime(2024, 3, 10, 7, 15, tzinfo=timezone.utc),
            datetime(2024, 3, 10, 5, 30, tzinfo=new_york),
        )
        timeline = EmotionTimeline("spring", tuple(EmotionEvent(t, "neutral") for t in timestamps))
        window = timedelta(minutes=30)
        anchor_time = datetime(2024, 3, 10, tzinfo=new_york)
        aligned = align_timelines_by_window((timeline, empty_timeline), window, anchor, anchor_time)
        assert tuple(index for index, (event, _) in aligned.items() if event is not None) == occupied
        assert temporal_distance(timeline, empty_timeline, window, anchor, anchor_time) == float(len(occupied))

    @pytest.mark.parametrize(
        "anchor,occupied,grid",
        [("start", (0, 5), range(6)), ("explicit", (-4,), range(-4, 1))],
    )
    def test_spring_forward_grid_includes_mixed_zone_extremes(
        self, empty_timeline, new_york, anchor, occupied, grid
    ):
        midnight = datetime(2024, 3, 10, tzinfo=new_york)
        if anchor == "start":
            timestamps = midnight, datetime(2024, 3, 10, 9, tzinfo=timezone.utc)
            anchor_time = None
        else:
            timestamps = (datetime(2024, 3, 10, 5, tzinfo=timezone.utc),)
            anchor_time = midnight + timedelta(hours=4)
        timeline = EmotionTimeline("spring", tuple(EmotionEvent(t, "neutral") for t in timestamps))
        window = timedelta(hours=1)

        for pair, column in (((timeline, empty_timeline), 0), ((empty_timeline, timeline), 1)):
            aligned = align_timelines_by_window(pair, window, anchor, anchor_time)
            assert tuple(aligned) == tuple(grid)
            assert tuple(index for index, row in aligned.items() if row[column] is not None) == occupied
            assert temporal_distance(*pair, window, anchor, anchor_time) == float(len(occupied))

    @pytest.mark.parametrize("transition", ["spring-forward", "fall-back"])
    def test_mixed_zone_fractional_transition_boundaries(self, empty_timeline, new_york, transition):
        if transition == "spring-forward":
            anchor_time = datetime(2024, 3, 10, 1, 59, 59, 800000, tzinfo=new_york)
            boundary = datetime(2024, 3, 10, 7, tzinfo=timezone.utc)
            last = datetime(2024, 3, 10, 3, 0, 0, 100000, tzinfo=new_york)
            occupied = (0, 1, 2, 36002, 36003)
        else:
            anchor_time = datetime(2024, 11, 3, 1, 59, 59, 800000, tzinfo=new_york)
            boundary = datetime(2024, 11, 3, 6, tzinfo=timezone.utc)
            last = datetime(2024, 11, 3, 2, 0, 0, 100000, tzinfo=new_york)
            occupied = (0, 1, 3)
        timestamps = (
            boundary - timedelta(microseconds=100001),
            boundary - timedelta(milliseconds=100),
            boundary,
            last,
        )
        timeline = EmotionTimeline("transition", tuple(EmotionEvent(t, "neutral") for t in timestamps))
        window = timedelta(milliseconds=100)

        aligned = align_timelines_by_window((timeline, empty_timeline), window, "explicit", anchor_time)
        assert tuple(index for index, (event, _) in aligned.items() if event is not None) == occupied
        assert temporal_distance(empty_timeline, timeline, window, "explicit", anchor_time) == float(len(occupied))

    def test_end_anchor_preserves_second_fold(self, empty_timeline, new_york):
        first = datetime(2024, 11, 3, 5, 40, tzinfo=timezone.utc)
        last = datetime(2024, 11, 3, 1, 30, tzinfo=new_york, fold=1)
        timeline = EmotionTimeline("fall", (EmotionEvent(first, "neutral"), EmotionEvent(last, "neutral")))
        window = timedelta(minutes=30)

        aligned = align_timelines_by_window((timeline, empty_timeline), window, "end")
        assert tuple(aligned) == (0, 1)
        assert tuple(index for index, (event, _) in aligned.items() if event is not None) == (1,)
        assert temporal_distance(timeline, empty_timeline, window, "end") == 1.0

    @pytest.mark.parametrize("mixed_zones", [False, True], ids=["same-zone", "mixed-zones"])
    def test_one_empty_across_fall_back(self, empty_timeline, new_york, mixed_zones):
        first = datetime(2024, 11, 3, 1, 30, tzinfo=new_york)
        second = first.replace(fold=1)
        if mixed_zones:
            first = first.astimezone(timezone.utc)
            second = second.astimezone(timezone.utc)
        timeline = EmotionTimeline("fall", tuple(EmotionEvent(t, "neutral") for t in (
            first, second, datetime(2024, 11, 3, 3, tzinfo=new_york)
        )))
        window = timedelta(minutes=30)
        anchor_time = datetime(2024, 11, 3, tzinfo=new_york)
        aligned = align_timelines_by_window((timeline, empty_timeline), window, "explicit", anchor_time)
        assert tuple(index for index, (event, _) in aligned.items() if event is not None) == (3, 6)
        assert temporal_distance(timeline, empty_timeline, window, "explicit", anchor_time) == 2.0
    
    def test_identical_timelines(
        self,
        multi_event_timeline: EmotionTimeline
    ):
        dist = temporal_distance(
            multi_event_timeline,
            multi_event_timeline,
            window=timedelta(hours=1)
        )
        assert dist == 0.0
    
    def test_symmetric(
        self,
        multi_event_timeline: EmotionTimeline,
        sparse_timeline: EmotionTimeline
    ):
        dist_ab = temporal_distance(
            multi_event_timeline,
            sparse_timeline,
            window=timedelta(hours=1)
        )
        dist_ba = temporal_distance(
            sparse_timeline,
            multi_event_timeline,
            window=timedelta(hours=1)
        )
        assert dist_ab == dist_ba
    
    def test_deterministic(
        self,
        multi_event_timeline: EmotionTimeline,
        sparse_timeline: EmotionTimeline
    ):
        dist1 = temporal_distance(
            multi_event_timeline,
            sparse_timeline,
            window=timedelta(hours=1)
        )
        dist2 = temporal_distance(
            multi_event_timeline,
            sparse_timeline,
            window=timedelta(hours=1)
        )
        assert dist1 == dist2
    
    def test_non_overlapping_timelines(self, base_time: datetime):
        events_a = (
            EmotionEvent(timestamp=base_time, emotion_label="positive"),
        )
        events_b = (
            EmotionEvent(timestamp=base_time + timedelta(days=10), emotion_label="negative"),
        )
        timeline_a = EmotionTimeline(subject_id="a", events=events_a)
        timeline_b = EmotionTimeline(subject_id="b", events=events_b)
        
        dist = temporal_distance(timeline_a, timeline_b, window=timedelta(hours=1))
        assert dist > 0.0
    
    def test_perfectly_aligned_different_emotions(self, base_time: datetime):
        events_a = (
            EmotionEvent(timestamp=base_time, emotion_label="positive"),
            EmotionEvent(timestamp=base_time + timedelta(hours=1), emotion_label="positive"),
        )
        events_b = (
            EmotionEvent(timestamp=base_time + timedelta(minutes=30), emotion_label="negative"),
            EmotionEvent(timestamp=base_time + timedelta(hours=1, minutes=30), emotion_label="negative"),
        )
        timeline_a = EmotionTimeline(subject_id="a", events=events_a)
        timeline_b = EmotionTimeline(subject_id="b", events=events_b)
        
        dist = temporal_distance(timeline_a, timeline_b, window=timedelta(hours=1))
        assert dist == 0.0


# Tests for proximity_matrix

class TestProximityMatrix:
    
    def test_empty_input(self):
        result = proximity_matrix(timelines=(), window=timedelta(hours=1))
        assert result == []
    
    def test_single_timeline(self, single_event_timeline: EmotionTimeline):
        result = proximity_matrix(
            timelines=(single_event_timeline,),
            window=timedelta(hours=1)
        )
        assert len(result) == 1
        assert len(result[0]) == 1
        assert result[0][0] == 0.0
    
    def test_diagonal_is_zero(
        self,
        multi_event_timeline: EmotionTimeline,
        sparse_timeline: EmotionTimeline,
        dense_timeline: EmotionTimeline
    ):
        result = proximity_matrix(
            timelines=(multi_event_timeline, sparse_timeline, dense_timeline),
            window=timedelta(hours=1)
        )
        
        for i in range(len(result)):
            assert result[i][i] == 0.0
    
    def test_symmetric(
        self,
        multi_event_timeline: EmotionTimeline,
        sparse_timeline: EmotionTimeline,
        dense_timeline: EmotionTimeline
    ):
        result = proximity_matrix(
            timelines=(multi_event_timeline, sparse_timeline, dense_timeline),
            window=timedelta(hours=1)
        )
        
        n = len(result)
        for i in range(n):
            for j in range(n):
                assert result[i][j] == result[j][i]
    
    def test_square_matrix(
        self,
        multi_event_timeline: EmotionTimeline,
        sparse_timeline: EmotionTimeline
    ):
        result = proximity_matrix(
            timelines=(multi_event_timeline, sparse_timeline),
            window=timedelta(hours=1)
        )
        
        assert len(result) == 2
        assert all(len(row) == 2 for row in result)
    
    def test_deterministic(
        self,
        multi_event_timeline: EmotionTimeline,
        sparse_timeline: EmotionTimeline,
        dense_timeline: EmotionTimeline
    ):
        result1 = proximity_matrix(
            timelines=(multi_event_timeline, sparse_timeline, dense_timeline),
            window=timedelta(hours=1)
        )
        result2 = proximity_matrix(
            timelines=(multi_event_timeline, sparse_timeline, dense_timeline),
            window=timedelta(hours=1)
        )
        
        assert result1 == result2
    
    def test_uses_temporal_distance(
        self,
        multi_event_timeline: EmotionTimeline,
        sparse_timeline: EmotionTimeline
    ):
        matrix = proximity_matrix(
            timelines=(multi_event_timeline, sparse_timeline),
            window=timedelta(hours=1)
        )
        
        direct_dist = temporal_distance(
            multi_event_timeline,
            sparse_timeline,
            window=timedelta(hours=1)
        )
        
        assert matrix[0][1] == direct_dist
        assert matrix[1][0] == direct_dist
    
    def test_all_empty_timelines(self, empty_timeline: EmotionTimeline):
        result = proximity_matrix(
            timelines=(empty_timeline, empty_timeline),
            window=timedelta(hours=1)
        )
        
        assert result == [[0.0, 0.0], [0.0, 0.0]]
    
    def test_mixed_empty_and_non_empty(
        self,
        empty_timeline: EmotionTimeline,
        dense_timeline: EmotionTimeline,
        single_event_timeline: EmotionTimeline,
    ):
        result = proximity_matrix(
            timelines=(dense_timeline, empty_timeline, single_event_timeline),
            window=timedelta(hours=1),
        )
        assert result == [[0.0, 3.0, 2.0], [3.0, 0.0, 1.0], [2.0, 1.0, 0.0]]


# Edge case tests

class TestEdgeCases:
    
    def test_very_small_window(self, base_time: datetime):
        events = (
            EmotionEvent(timestamp=base_time, emotion_label="positive"),
            EmotionEvent(timestamp=base_time + timedelta(seconds=1), emotion_label="negative"),
        )
        timeline = EmotionTimeline(subject_id="tiny", events=events)
        
        result = align_timelines_by_window(
            timelines=(timeline,),
            window=timedelta(milliseconds=100),
            anchor="start"
        )
        
        assert len(result) >= 1
    
    def test_very_large_window(self, multi_event_timeline: EmotionTimeline):
        result = align_timelines_by_window(
            timelines=(multi_event_timeline,),
            window=timedelta(days=365),
            anchor="start"
        )
        
        assert len(result) == 1
        assert result[0][0] is not None
    
    def test_unequal_length_timelines(self, base_time: datetime):
        events_short = (
            EmotionEvent(timestamp=base_time, emotion_label="positive"),
        )
        events_long = tuple(
            EmotionEvent(
                timestamp=base_time + timedelta(hours=i),
                emotion_label="neutral"
            )
            for i in range(10)
        )
        
        short = EmotionTimeline(subject_id="short", events=events_short)
        long = EmotionTimeline(subject_id="long", events=events_long)
        
        result = align_timelines_by_window(
            timelines=(short, long),
            window=timedelta(hours=1),
            anchor="start"
        )
        
        for window_idx, events in result.items():
            assert len(events) == 2
        
        dist = temporal_distance(short, long, window=timedelta(hours=1))
        assert dist > 0.0
    
    def test_same_timestamp_different_timelines(self, base_time: datetime):
        event = EmotionEvent(timestamp=base_time, emotion_label="positive")
        timeline_a = EmotionTimeline(subject_id="a", events=(event,))
        timeline_b = EmotionTimeline(subject_id="b", events=(event,))
        
        dist = temporal_distance(timeline_a, timeline_b, window=timedelta(hours=1))
        assert dist == 0.0
