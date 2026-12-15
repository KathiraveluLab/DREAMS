# dreams_app/analytics/time_aware_proximity.py

"""
Time-aware proximity and comparison for EmotionTimeline objects.
Purely structural - no ML, statistics, or interpretation.
"""

from datetime import datetime, timedelta, timezone
from typing import Tuple, Dict, Optional, List, Literal, Iterator, cast
from zoneinfo import ZoneInfo

from .emotion_timeline import EmotionTimeline, EmotionEvent


_UTC_OFFSET_BOUND = timedelta(days=1)
_SECOND = timedelta(seconds=1)


def _validate_alignment(window: timedelta, anchor: str, anchor_time: Optional[datetime]) -> None:
    if window <= timedelta(0):
        raise ValueError("Window must be a positive timedelta")
    if anchor == "explicit" and anchor_time is None:
        raise ValueError("anchor_time required when anchor='explicit'")


def _can_floor_window_index(timestamp: datetime, base: datetime) -> bool:
    # Shared tzinfo uses wall-clock arithmetic. A fixed-offset grid also has
    # uniform elapsed widths when compared with dates in another time zone.
    return timestamp.tzinfo is base.tzinfo or isinstance(base.tzinfo, timezone)


def _mixed_window_indices(
    timestamp: datetime, base: datetime, window: timedelta, *, before_base: bool = False
) -> Iterator[int]:
    # A boundary's UTC offset is strictly between minus and plus 24 hours.
    # Use that bound for searching, never for the returned grid's extent.
    wall_base = base.replace(tzinfo=None)
    utc_delta = timestamp.replace(tzinfo=None) - wall_base - (timestamp.utcoffset() or timedelta(0))
    first = max((utc_delta - _UTC_OFFSET_BOUND) // window, -((wall_base - datetime.min) // window))
    index = min((utc_delta + _UTC_OFFSET_BOUND) // window, (datetime.max - wall_base) // window - 1)
    if before_base:
        index = min(index, -1)
    if index < first:
        return

    # For the end anchor, the original endpoint can carry fold=1. Arithmetic
    # would reset it, so preserve it for the first comparison in the search.
    right = base if before_base and index == -1 else base + (index + 1) * window
    right_after_event = right > timestamp
    by_second = type(base.tzinfo) is ZoneInfo and window < _SECOND

    while index >= first:
        boundary = base + index * window
        block_first = index
        if by_second:
            # TZif transitions and offsets are in whole seconds (RFC 9636).
            # Offset and fold are constant within this wall-clock second.
            whole_steps = timedelta(microseconds=boundary.microsecond) // window
            block_first = max(first, index - whole_steps)

        # Find the last boundary at or before the event in this block. A
        # window contains the event where that predicate changes to false.
        cutoff = index + (timestamp - boundary) // window
        if block_first <= cutoff < index:
            yield cutoff
        elif cutoff >= index and right_after_event:
            yield index
        right_after_event = cutoff < block_first
        index = block_first - 1


def _end_window_base(start: datetime, end: datetime, window: timedelta) -> datetime:
    if _can_floor_window_index(start, end):
        steps = max(0, -((start - end) // window))
        return end - steps * window

    if end <= start:
        return end - timedelta(0)
    index = next(_mixed_window_indices(start, end, window, before_base=True), None)
    if index is None:
        raise OverflowError("date value out of range")
    return end + index * window


def _window_grid(
    timestamps: List[datetime],
    window: timedelta,
    anchor: str,
    anchor_time: Optional[datetime],
) -> Tuple[datetime, range, set[int]]:
    start = min(timestamps)
    end = max(timestamps)
    if anchor == "start":
        base = start
    elif anchor == "end":
        base = _end_window_base(start, end, window)
    else:
        base = cast(datetime, anchor_time)
    occupied = set()
    for timestamp in timestamps:
        if _can_floor_window_index(timestamp, base):
            occupied.add((timestamp - base) // window)
        else:
            occupied.update(_mixed_window_indices(timestamp, base, window))

    # Retain the original grid and extend it only as far as proven occupancy.
    # Elapsed-time subtraction alone can miss wall-clock indices across DST.
    first = min(0, (start - base) // window, min(occupied, default=0))
    last = max(0, (end - base) // window, max(occupied, default=0))
    return base, range(first, last + 1), occupied


def _occupied_window_count(
    timeline: EmotionTimeline,
    window: timedelta,
    anchor: str,
    anchor_time: Optional[datetime],
) -> int:
    timestamps = [event.timestamp for event in timeline.events]
    _, _, occupied = _window_grid(timestamps, window, anchor, anchor_time)
    return len(occupied)


def align_timelines_by_window(
    timelines: Tuple[EmotionTimeline, ...],
    window: timedelta,
    anchor: Literal["start", "end", "explicit"],
    anchor_time: Optional[datetime] = None
) -> Dict[int, Tuple[Optional[EmotionEvent], ...]]:
    """
    Align timelines into fixed windows. At most one event per timeline per window.
    Returns dict mapping window index to tuple of events (None if missing).
    With anchor="explicit", events before anchor_time fall in negative window
    indices.
    """
    _validate_alignment(window, anchor, anchor_time)
    
    if not timelines:
        return {}
    
    all_empty = all(timeline.is_empty() for timeline in timelines)
    if all_empty:
        return {}
    
    all_timestamps: List[datetime] = []
    for timeline in timelines:
        for event in timeline.events:
            all_timestamps.append(event.timestamp)
    
    if not all_timestamps:
        return {}
    
    window_start_base, indices, _ = _window_grid(all_timestamps, window, anchor, anchor_time)
    
    result: Dict[int, Tuple[Optional[EmotionEvent], ...]] = {}
    
    for window_idx in indices:
        window_start = window_start_base + (window_idx * window)
        window_end = window_start + window
        
        events_in_window: List[Optional[EmotionEvent]] = []
        
        for timeline in timelines:
            selected_event: Optional[EmotionEvent] = None
            
            # Select earliest event in window (deterministic)
            for event in timeline.events:
                if window_start <= event.timestamp < window_end:
                    selected_event = event
                    break
            
            events_in_window.append(selected_event)
        
        result[window_idx] = tuple(events_in_window)
    
    return result


def temporal_distance(
    a: EmotionTimeline,
    b: EmotionTimeline,
    window: timedelta,
    anchor: Literal["start", "end", "explicit"] = "start",
    anchor_time: Optional[datetime] = None
) -> float:
    """
    Distance between timelines based on presence/absence in windows.
    Symmetric, deterministic. Zero only for perfect alignment.
    """
    # Empty timelines are treated as perfectly aligned by definition
    if a.is_empty() and b.is_empty():
        return 0.0
    
    if a.is_empty() or b.is_empty():
        _validate_alignment(window, anchor, anchor_time)
        non_empty = a if not a.is_empty() else b
        return float(_occupied_window_count(non_empty, window, anchor, anchor_time))
    
    aligned = align_timelines_by_window(
        timelines=(a, b),
        window=window,
        anchor=anchor,
        anchor_time=anchor_time
    )
    
    if not aligned:
        return 0.0
    
    mismatches = 0
    total_windows = len(aligned)
    
    for window_idx, events in aligned.items():
        event_a = events[0]
        event_b = events[1]
        
        a_present = event_a is not None
        b_present = event_b is not None
        
        if a_present != b_present:
            mismatches += 1
    
    if total_windows == 0:
        return 0.0
    
    return float(mismatches)


def proximity_matrix(
    timelines: Tuple[EmotionTimeline, ...],
    window: timedelta
) -> List[List[float]]:
    """
    Pairwise distance matrix. Square, symmetric, diagonal = 0.
    """
    n = len(timelines)
    
    if n == 0:
        return []
    
    matrix: List[List[float]] = [[0.0] * n for _ in range(n)]
    
    for i in range(n):
        for j in range(i + 1, n):
            dist = temporal_distance(timelines[i], timelines[j], window)
            matrix[i][j] = dist
            matrix[j][i] = dist
    
    return matrix
