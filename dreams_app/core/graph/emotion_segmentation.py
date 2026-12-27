# dreams_app/analytics/emotion_segmentation.py

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import List, Tuple

from .emotion_timeline import EmotionTimeline, EmotionEvent


__all__ = ['TimeWindow', 'segment_timeline_by_gaps']
"""
Temporal Segmentation Utilities (PR-4)

Provides structural utilities for slicing and aligning EmotionTimeline objects.
Performs segmentation and alignment without aggregation or comparison.

Key Features:
- Fixed-duration window segmentation
- Gap-based timeline splitting
- Multi-timeline alignment to shared windows

Design Principles:
- Immutable operations (returns new EmotionTimeline objects)
- Preserves all events (no data loss)
- Deterministic and side-effect free
- Window boundaries: [start, end) convention

Dependencies: EmotionTimeline and EmotionEvent from emotion_timeline.py
"""

from datetime import datetime, timedelta, timezone
from heapq import heappop, heappush
from itertools import pairwise
from typing import List, Dict, Tuple, Optional, Sequence
from dataclasses import dataclass
from .emotion_timeline import EmotionTimeline, EmotionEvent


__all__ = [
    'TimeWindow',
    'segment_timeline_fixed_windows',
    'segment_timeline_by_gaps',
    'align_timelines_to_windows',
]


@dataclass(frozen=True)
class TimeWindow:
    start_time: datetime
    end_time: datetime
    
    def __post_init__(self) -> None:
        if self.start_time > self.end_time:
            raise ValueError(
                f"start_time must be <= end_time: "
                f"{self.start_time} > {self.end_time}"
            )
    
    def duration(self) -> float:
        return (self.end_time - self.start_time).total_seconds()
    """
    Time window with explicit boundaries [start_time, end_time).
    
    Attributes:
        start_time: Start of window (inclusive)
        end_time: End of window (exclusive)
        index: Optional numeric index
    """
    start_time: datetime
    end_time: datetime
    index: Optional[int] = None
    
    def __post_init__(self):
        if self.end_time <= self.start_time:
            raise ValueError(f"end_time must be after start_time: {self.start_time} >= {self.end_time}")
    
    def duration(self) -> timedelta:
        """Return the duration of this window."""
        return self.end_time - self.start_time
    
    def contains(self, timestamp: datetime) -> bool:
        """Check if timestamp falls within [start, end)."""
        return self.start_time <= timestamp < self.end_time
    
    def __repr__(self) -> str:
        """Return string representation for debugging."""
        idx_str = f"idx={self.index}, " if self.index is not None else ""
        return f"TimeWindow({idx_str}{self.start_time.isoformat()} to {self.end_time.isoformat()})"


def _events_in_timeline_order(
    events: Sequence[EmotionEvent],
) -> Tuple[EmotionEvent, ...]:
    if all(not left.timestamp > right.timestamp for left, right in pairwise(events)):
        return tuple(events)

    # An aware subsequence can fail the constructor's adjacent comparisons.
    # Same-tzinfo comparisons use wall time, so UTC sort alone is insufficient.
    by_timezone: Dict[int, List[Tuple[int, EmotionEvent]]] = {}
    for position, event in enumerate(events):
        by_timezone.setdefault(id(event.timestamp.tzinfo), []).append((position, event))

    heads = []

    def push_head(group):
        head = next(group, None)
        if head is not None:
            position, event = head
            heappush(
                heads,
                (event.timestamp.astimezone(timezone.utc), position, event, group),
            )

    for group in by_timezone.values():
        group.sort(key=lambda item: item[1].timestamp)
        push_head(iter(group))

    # An offset change can move a group's next UTC head backward. If it
    # does, it is still the minimum, and adjacency within that group uses
    # wall time. Any head chosen from another group was already in the heap
    # at the previous selection, so its UTC time cannot be earlier.
    ordered = []
    while heads:
        _, _, event, group = heappop(heads)
        ordered.append(event)
        push_head(group)
    return tuple(ordered)


def segment_timeline_fixed_windows(
    timeline: EmotionTimeline,
    window_duration: timedelta,
    anchor_time: Optional[datetime] = None,
) -> List[Tuple[TimeWindow, EmotionTimeline]]:
    """
    Segment timeline into fixed-duration windows.

    Returns new EmotionTimeline objects for each window. Preserves all events.
    Empty windows included. Window boundaries: [start, end).

    Aware timestamps use elapsed time from the anchor and UTC boundaries.
    Naive timestamps use naive datetime arithmetic. Event objects are retained
    in input order within each window when that order satisfies EmotionTimeline.
    Aware subsequences that violate its ordering use a deterministic native
    datetime order, which can differ from absolute chronology across a fold.

    Args:
        timeline: EmotionTimeline to segment
        window_duration: Duration of each window (must be positive)
        anchor_time: Reference time for alignment (defaults to timeline start)

    Returns:
        List of (TimeWindow, EmotionTimeline) tuples ordered by window index.

    Raises:
        TypeError: If arguments have wrong types or awareness is mixed, including
                   a naive anchor that generates aware boundaries
        ValueError: If window_duration <= 0 or empty timeline without anchor_time
        OverflowError: If UTC conversion or a boundary exceeds datetime's range
    """
    if not isinstance(timeline, EmotionTimeline):
        raise TypeError(
            f"timeline must be an EmotionTimeline, got {type(timeline).__name__}"
        )
    if not isinstance(window_duration, timedelta):
        raise TypeError(
            f"window_duration must be a timedelta, got {type(window_duration).__name__}"
        )
    if window_duration <= timedelta(0):
        raise ValueError("window_duration must be positive")
    if anchor_time is not None and not isinstance(anchor_time, datetime):
        raise TypeError("anchor_time must be a datetime or None")

    # Handle empty timeline
    if timeline.is_empty():
        if anchor_time is None:
            raise ValueError("Cannot segment empty timeline without anchor_time")
        return []

    if anchor_time is None:
        anchor_time = timeline.events[0].timestamp
    anchor_is_aware = anchor_time.utcoffset() is not None
    anchor = anchor_time.astimezone(timezone.utc) if anchor_is_aware else anchor_time

    buckets: Dict[int, List[EmotionEvent]] = {}
    for event in timeline.events:
        timestamp = event.timestamp
        if (timestamp.utcoffset() is not None) != anchor_is_aware:
            raise TypeError("Cannot mix naive and aware timestamps")
        coordinate = timestamp.astimezone(timezone.utc) if anchor_is_aware else timestamp
        index = (coordinate - anchor) // window_duration
        buckets.setdefault(index, []).append(event)

    segments: List[Tuple[TimeWindow, EmotionTimeline]] = []
    for window_idx in range(min(buckets), max(buckets) + 1):
        window_start = anchor + window_idx * window_duration
        window_end = window_start + window_duration
        # A custom tzinfo may return a known offset at a generated boundary.
        if not anchor_is_aware and (
            window_start.utcoffset() is not None
            or window_end.utcoffset() is not None
        ):
            raise TypeError("Naive window boundaries must remain naive")
        window = TimeWindow(
            start_time=window_start,
            end_time=window_end,
            index=window_idx,
        )
        segment_timeline = EmotionTimeline(
            subject_id=timeline.subject_id,
            events=_events_in_timeline_order(buckets.get(window_idx, ())),
        )
        segments.append((window, segment_timeline))

    return segments


def segment_timeline_by_gaps(
    timeline: EmotionTimeline,
    gap_threshold: timedelta
) -> List[Tuple[TimeWindow, EmotionTimeline]]:
    """
    Split timeline at points where time gaps exceed threshold.
    
    Identifies session boundaries or recording breaks. Each continuous sequence
    becomes a separate segment.
    
    Args:
        timeline: EmotionTimeline to split
        gap_threshold: Minimum gap to trigger split (must be positive)
    
    Returns:
        List of (TimeWindow, EmotionTimeline) tuples ordered chronologically.
        Each segment contains continuous events with gaps < threshold.
    
    Raises:
        TypeError: If arguments have wrong types
        ValueError: If gap_threshold <= 0
    """
    if not isinstance(timeline, EmotionTimeline):
        raise TypeError(f"timeline must be an EmotionTimeline, got {type(timeline).__name__}")
    if not isinstance(gap_threshold, timedelta):
        raise TypeError(f"gap_threshold must be a timedelta, got {type(gap_threshold).__name__}")
    if gap_threshold <= timedelta(0):
        raise ValueError("gap_threshold must be positive")
    
    if timeline.is_empty():
        return []
    
    segments: List[Tuple[TimeWindow, EmotionTimeline]] = []
    current_events: List[EmotionEvent] = [timeline.events[0]]
    # Handle empty timeline
    if timeline.is_empty():
        return []
    
    # Handle single event
    if len(timeline.events) == 1:
        event = timeline.events[0]
        window = TimeWindow(
            start_time=event.timestamp,
            end_time=event.timestamp + timedelta(microseconds=1),
            index=0
        )
        segment_timeline = EmotionTimeline(subject_id=timeline.subject_id, events=(event,))
        return [(window, segment_timeline)]
    
    # Split based on gaps
    segments: List[Tuple[TimeWindow, EmotionTimeline]] = []
    current_segment_events = [timeline.events[0]]
    segment_start = timeline.events[0].timestamp
    
    for i in range(1, len(timeline.events)):
        prev_event = timeline.events[i - 1]
        curr_event = timeline.events[i]
        gap = curr_event.timestamp - prev_event.timestamp
        
        if gap > gap_threshold:
            window = TimeWindow(
                start_time=current_events[0].timestamp,
                end_time=current_events[-1].timestamp + timedelta(seconds=1)
            )
            segment_timeline = EmotionTimeline(
                subject_id=timeline.subject_id,
                events=tuple(current_events)
            )
            segments.append((window, segment_timeline))
            current_events = [curr_event]
        else:
            current_events.append(curr_event)
    
    if current_events:
        window = TimeWindow(
            start_time=current_events[0].timestamp,
            end_time=current_events[-1].timestamp + timedelta(seconds=1)
        )
        segment_timeline = EmotionTimeline(
            subject_id=timeline.subject_id,
            events=tuple(current_events)
        )
        segments.append((window, segment_timeline))
    
    return segments


def align_timelines_to_windows(
    timelines: List[EmotionTimeline],
    windows: List[TimeWindow]
) -> Dict[int, List[EmotionTimeline]]:
    """
    Align multiple timelines to shared window boundaries.
    
    Extracts events from each timeline that fall within each window.
    Returns aligned segments as new EmotionTimeline objects.
    
    Args:
        timelines: List of EmotionTimeline objects to align
        windows: List of TimeWindow objects defining boundaries
    
    Returns:
        Dict mapping window index to list of aligned segments.
        Format: {window_index: [timeline_1_segment, timeline_2_segment, ...]}
        Empty segments included as empty EmotionTimeline objects.
    
    Raises:
        TypeError: If arguments have wrong types
        ValueError: If timelines or windows lists are empty
    """
    # Validate inputs
    if not isinstance(timelines, list):
        raise TypeError(f"timelines must be a list, got {type(timelines).__name__}")
    if not isinstance(windows, list):
        raise TypeError(f"windows must be a list, got {type(windows).__name__}")
    if not timelines:
        raise ValueError("timelines list cannot be empty")
    if not windows:
        raise ValueError("windows list cannot be empty")
    
    # Validate timeline types
    for i, timeline in enumerate(timelines):
        if not isinstance(timeline, EmotionTimeline):
            raise TypeError(f"timelines[{i}] must be an EmotionTimeline, got {type(timeline).__name__}")
    
    # Validate window types
    for i, window in enumerate(windows):
        if not isinstance(window, TimeWindow):
            raise TypeError(f"windows[{i}] must be a TimeWindow, got {type(window).__name__}")
    
    # Align each timeline to each window
    aligned: Dict[int, List[EmotionTimeline]] = {}
    
    for window in windows:
        window_index = window.index if window.index is not None else windows.index(window)
        aligned_segments = []
        
        for timeline in timelines:
            # Extract events within this window
            events_in_window = [
                event for event in timeline.events
                if window.contains(event.timestamp)
            ]
            
            # Create new EmotionTimeline for this segment
            segment_timeline = EmotionTimeline(subject_id=timeline.subject_id, events=tuple(events_in_window))
            aligned_segments.append(segment_timeline)
        
        aligned[window_index] = aligned_segments
    
    return aligned
