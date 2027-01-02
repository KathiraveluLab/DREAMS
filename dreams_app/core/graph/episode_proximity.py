# dreams_app/analytics/episode_proximity.py

from datetime import datetime, timedelta, timezone
from enum import Enum

from .emotion_episode import Episode


__all__ = [
    'ProximityRelation',
    'compute_temporal_overlap',
    'compute_temporal_gap',
    'are_episodes_adjacent',
    'classify_episode_proximity',
]


class ProximityRelation(Enum):
    OVERLAPPING = "overlapping"
    ADJACENT = "adjacent"
    DISJOINT = "disjoint"


def _coordinate(ts: datetime) -> datetime:
    """Convert aware timestamps to UTC so elapsed time is accurate across DST."""
    return ts.astimezone(timezone.utc) if ts.utcoffset() is not None else ts


def compute_temporal_overlap(
    episode_a: Episode,
    episode_b: Episode
) -> float:
    if not isinstance(episode_a, Episode):
        raise TypeError(f"episode_a must be an Episode, got {type(episode_a).__name__}")
    if not isinstance(episode_b, Episode):
        raise TypeError(f"episode_b must be an Episode, got {type(episode_b).__name__}")

    start_a = _coordinate(episode_a.start_time)
    end_a = _coordinate(episode_a.end_time)
    start_b = _coordinate(episode_b.start_time)
    end_b = _coordinate(episode_b.end_time)

    duration_a = (end_a - start_a).total_seconds()
    duration_b = (end_b - start_b).total_seconds()

    if duration_a == 0.0 and duration_b == 0.0:
        return 1.0 if start_a == start_b else 0.0

    overlap_start = max(start_a, start_b)
    overlap_end = min(end_a, end_b)

    if overlap_start >= overlap_end:
        return 0.0

    overlap_duration = (overlap_end - overlap_start).total_seconds()
    min_duration = min(duration_a, duration_b) if min(duration_a, duration_b) > 0 else max(duration_a, duration_b)

    return overlap_duration / min_duration


def compute_temporal_gap(
    episode_a: Episode,
    episode_b: Episode
) -> float:
    if not isinstance(episode_a, Episode):
        raise TypeError(f"episode_a must be an Episode, got {type(episode_a).__name__}")
    if not isinstance(episode_b, Episode):
        raise TypeError(f"episode_b must be an Episode, got {type(episode_b).__name__}")

    start_a = _coordinate(episode_a.start_time)
    end_a = _coordinate(episode_a.end_time)
    start_b = _coordinate(episode_b.start_time)
    end_b = _coordinate(episode_b.end_time)

    if end_a <= start_b:
        gap = (start_b - end_a).total_seconds()
    elif end_b <= start_a:
        gap = (start_a - end_b).total_seconds()
    else:
        gap = 0.0

    return max(0.0, gap)


def are_episodes_adjacent(
    episode_a: Episode,
    episode_b: Episode,
    adjacency_threshold: timedelta = timedelta(0)
) -> bool:
    if not isinstance(episode_a, Episode):
        raise TypeError(f"episode_a must be an Episode, got {type(episode_a).__name__}")
    if not isinstance(episode_b, Episode):
        raise TypeError(f"episode_b must be an Episode, got {type(episode_b).__name__}")
    if not isinstance(adjacency_threshold, timedelta):
        raise TypeError(f"adjacency_threshold must be a timedelta, got {type(adjacency_threshold).__name__}")
    if adjacency_threshold < timedelta(0):
        raise ValueError("adjacency_threshold must be non-negative")
    
    overlap = compute_temporal_overlap(episode_a, episode_b)
    if overlap > 0.0:
        return False
    
    gap_seconds = compute_temporal_gap(episode_a, episode_b)
    threshold_seconds = adjacency_threshold.total_seconds()
    
    return gap_seconds <= threshold_seconds


def classify_episode_proximity(
    episode_a: Episode,
    episode_b: Episode,
    adjacency_threshold: timedelta = timedelta(0)
) -> ProximityRelation:
    if not isinstance(episode_a, Episode):
        raise TypeError(f"episode_a must be an Episode, got {type(episode_a).__name__}")
    if not isinstance(episode_b, Episode):
        raise TypeError(f"episode_b must be an Episode, got {type(episode_b).__name__}")
    if not isinstance(adjacency_threshold, timedelta):
        raise TypeError(f"adjacency_threshold must be a timedelta, got {type(adjacency_threshold).__name__}")
    if adjacency_threshold < timedelta(0):
        raise ValueError("adjacency_threshold must be non-negative")
    
    overlap = compute_temporal_overlap(episode_a, episode_b)
    if overlap > 0.0:
        return ProximityRelation.OVERLAPPING
    
    gap_seconds = compute_temporal_gap(episode_a, episode_b)
    if gap_seconds <= adjacency_threshold.total_seconds():
        return ProximityRelation.ADJACENT
    
    return ProximityRelation.DISJOINT
