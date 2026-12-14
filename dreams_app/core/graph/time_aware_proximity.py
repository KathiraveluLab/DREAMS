# dreams_app/analytics/time_aware_proximity.py

"""
Time-aware proximity and comparison for EmotionTimeline objects.
Purely structural - no ML, statistics, or interpretation.
"""

from datetime import datetime, timedelta, timezone
from typing import Tuple, Dict, Optional, List, Literal, cast

from .emotion_timeline import EmotionTimeline, EmotionEvent


_UTC_OFFSET_BOUND = timedelta(days=1)


def _validate_alignment(window: timedelta, anchor: str, anchor_time: Optional[datetime]) -> None:
    if window <= timedelta(0):
        raise ValueError("Window must be a positive timedelta")
    if anchor == "explicit" and anchor_time is None:
        raise ValueError("anchor_time required when anchor='explicit'")


def _can_floor_window_index(timestamp: datetime, base: datetime) -> bool:
    # Shared tzinfo uses wall-clock arithmetic. A fixed-offset grid also has
    # uniform elapsed widths when compared with dates in another time zone.
    return timestamp.tzinfo is base.tzinfo or isinstance(base.tzinfo, timezone)


def _end_window_base(start: datetime, end: datetime, window: timedelta) -> datetime:
    if _can_floor_window_index(start, end):
        steps = max(0, -((start - end) // window))
        return end - steps * window

    steps = 0
    start_offset = start.utcoffset()
    if start_offset is not None and end.utcoffset() is not None:
        # Skip boundaries that are later than start for every possible UTC offset.
        wall_span = end.replace(tzinfo=None) - start.replace(tzinfo=None)
        steps = max(0, (wall_span + start_offset - _UTC_OFFSET_BOUND) // window)
    boundary = end - steps * window if steps else end
    while boundary > start:
        boundary -= window
        steps += 1
    return end - steps * window


def _window_grid(
    timestamps: List[datetime],
    window: timedelta,
    anchor: str,
    anchor_time: Optional[datetime],
) -> Tuple[datetime, range]:
    start = min(timestamps)
    end = max(timestamps)
    if anchor == "start":
        base = start
    elif anchor == "end":
        base = _end_window_base(start, end, window)
    else:
        base = cast(datetime, anchor_time)
    first = min(0, (start - base) // window)
    last = max(0, (end - base) // window)
    return base, range(first, last + 1)


def _occupied_window_count(
    timeline: EmotionTimeline,
    window: timedelta,
    anchor: str,
    anchor_time: Optional[datetime],
) -> int:
    timestamps = [event.timestamp for event in timeline.events]
    base, indices = _window_grid(timestamps, window, anchor, anchor_time)
    occupied = set()
    for timestamp in timestamps:
        if _can_floor_window_index(timestamp, base):
            index = (timestamp - base) // window
            if index in indices:
                occupied.add(index)
            continue

        # Across zones a DST transition can make a wall-clock window wider,
        # narrower, or overlap another window. Use the aligner's comparisons.
        candidates = indices
        offset = timestamp.utcoffset()
        if offset is not None:
            # A datetime UTC offset is strictly between minus and plus 24 hours.
            utc_delta = timestamp.replace(tzinfo=None) - base.replace(tzinfo=None) - offset
            first = (utc_delta - _UTC_OFFSET_BOUND) // window
            last = (utc_delta + _UTC_OFFSET_BOUND) // window
            candidates = range(max(first, indices.start), min(last + 1, indices.stop))
        for index in candidates:
            start = base + index * window
            if start <= timestamp < start + window:
                occupied.add(index)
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
    
    window_start_base, indices = _window_grid(all_timestamps, window, anchor, anchor_time)
    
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
