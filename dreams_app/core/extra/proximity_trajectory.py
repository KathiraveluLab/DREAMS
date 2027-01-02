import math
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import groupby
from typing import Dict, List, Optional, Tuple


CHIME_DIMENSIONS = ['Connectedness', 'Hope', 'Identity', 'Meaning', 'Empowerment']

# Minimum slope magnitude to classify a trend as improving or declining.
# Aligned with the default trend_threshold in detect_recovery_correlations.
TREND_THRESHOLD = 0.01


@dataclass
class PlaceVisit:
    """
    A single visit to a place type with its emotional context.

    place_type : category of place (e.g., 'church', 'park')
    timestamp  : when the visit occurred
    chime      : CHIME scores at time of visit
    """
    place_type: str
    timestamp: datetime
    chime: Dict[str, float]


@dataclass
class PlaceTypeTrajectory:
    """
    Emotional trajectory for a single place type over time.

    place_type   : category of place
    visits       : list of PlaceVisit objects, sorted by build_place_trajectories
    trend        : per-dimension slope across distinct visit times
    volatility   : RMS of standard deviations across CHIME dimensions
    visit_count  : total number of visits
    """
    place_type: str
    visits: List[PlaceVisit]
    trend: Dict[str, float]
    volatility: float
    visit_count: int

    @property
    def distinct_time_count(self) -> int:
        """Return how many different instants the visits span."""
        return len({_utc(visit.timestamp) for visit in self.visits})

    @property
    def has_distinct_visit_times(self) -> bool:
        """Return whether the visits span more than one instant, in any order."""
        return self.distinct_time_count > 1


def _utc(ts: datetime) -> datetime:
    """Normalize timestamps to UTC, interpreting naive timestamps as UTC."""
    if ts.utcoffset() is None:
        return ts.replace(tzinfo=timezone.utc)
    return ts.astimezone(timezone.utc)


def build_place_trajectories(
    visits: List[PlaceVisit],
) -> Dict[str, PlaceTypeTrajectory]:
    """
    Group visits by place type and compute emotional trajectory per type.

    For each place type, computes:
    - trend: linear slope of each CHIME dimension over ordered distinct times,
      using the mean score of simultaneous visits
    - volatility: RMS of the per-dimension standard deviations across all visits

    Args:
        visits: List of PlaceVisit objects, any order. Naive timestamps are
            treated as UTC, so they can be mixed with timezone-aware ones.

    Returns:
        Dict of place_type -> PlaceTypeTrajectory, grouped in chronological
        order of first visit per place type
    """
    sorted_visits = sorted(visits, key=lambda v: _utc(v.timestamp))

    grouped: Dict[str, List[PlaceVisit]] = {}
    for v in sorted_visits:
        grouped.setdefault(v.place_type, []).append(v)

    trajectories = {}
    for place_type, place_visits in grouped.items():
        n = len(place_visits)

        visit_variances = []
        for dim in CHIME_DIMENSIONS:
            scores = [v.chime.get(dim, 0.0) for v in place_visits]
            visit_mean = math.fsum(scores) / n
            squared_deviations = ((score - visit_mean) ** 2 for score in scores)
            visit_variances.append(math.fsum(squared_deviations) / n)

        volatility = math.sqrt(math.fsum(visit_variances) / len(CHIME_DIMENSIONS))

        # Average simultaneous visits so each timestamp has equal weight in the
        # regression. The visit count and volatility use individual visits.
        visits_by_time = [
            list(time_visits)
            for _, time_visits in groupby(place_visits, key=lambda v: _utc(v.timestamp))
        ]
        time_count = len(visits_by_time)
        if time_count < 2:
            trend = dict.fromkeys(CHIME_DIMENSIONS, 0.0)
        else:
            x_mean = (time_count - 1) / 2.0
            denominator = time_count * (time_count**2 - 1) / 12.0
            trend = {}
            for dim in CHIME_DIMENSIONS:
                time_scores = [
                    math.fsum(v.chime.get(dim, 0.0) for v in time_visits) / len(time_visits)
                    for time_visits in visits_by_time
                ]
                time_mean = math.fsum(time_scores) / time_count
                numerator = math.fsum(
                    (i - x_mean) * (score - time_mean)
                    for i, score in enumerate(time_scores)
                )
                trend[dim] = numerator / denominator

        trajectories[place_type] = PlaceTypeTrajectory(
            place_type=place_type,
            visits=place_visits,
            trend=trend,
            volatility=volatility,
            visit_count=n,
        )

    return trajectories


def detect_recovery_correlations(
    trajectories: Dict[str, PlaceTypeTrajectory],
    recovery_dimensions: Optional[List[str]] = None,
    min_visits: int = 2,
    trend_threshold: float = TREND_THRESHOLD,
) -> List[Tuple[str, str, float]]:
    """
    Detect place types where recovery-relevant CHIME dimensions are improving.

    A positive trend in Hope or Connectedness across visits to a place type
    suggests that place is contributing to recovery for this person.
    A trajectory must span at least two distinct visit times.

    Args:
        trajectories: Output of build_place_trajectories()
        recovery_dimensions: CHIME dimensions to check (default: Hope, Connectedness)
        min_visits: Minimum visits required for reliable trend
        trend_threshold: Minimum slope to count as meaningful improvement

    Returns:
        List of (place_type, dimension, slope) tuples where slope > threshold,
        sorted by slope descending
    """
    if recovery_dimensions is None:
        recovery_dimensions = ['Hope', 'Connectedness']

    correlations = []
    for place_type, traj in trajectories.items():
        if traj.visit_count < min_visits or not traj.has_distinct_visit_times:
            continue
        for dim in recovery_dimensions:
            slope = traj.trend.get(dim, 0.0)
            if slope > trend_threshold:
                correlations.append((place_type, dim, slope))

    return sorted(correlations, key=lambda x: x[2], reverse=True)


def get_dominant_trend_dimension(traj: PlaceTypeTrajectory) -> Tuple[str, float]:
    """
    Return the CHIME dimension with the strongest positive trend for a place type.

    Args:
        traj: PlaceTypeTrajectory

    Returns:
        (dimension_name, slope) for the dimension improving most
    """
    if not traj.trend:
        return ('None', 0.0)
    best_dim = max(traj.trend, key=traj.trend.get)
    return (best_dim, traj.trend[best_dim])


def summarize_trajectories(
    trajectories: Dict[str, PlaceTypeTrajectory],
) -> Dict[str, Dict]:
    """
    Produce a human-readable summary of all place type trajectories.

    For each place type, returns:
    - visit_count
    - dominant_trend: dimension improving most
    - trend_slope: slope of dominant dimension
    - trend_direction: 'improving', 'stable', or 'declining'
    - volatility

    Args:
        trajectories: Output of build_place_trajectories()

    Returns:
        Dict of place_type -> summary dict
    """
    summary = {}
    for place_type, traj in trajectories.items():
        best_dim, best_slope = get_dominant_trend_dimension(traj)

        if best_slope > TREND_THRESHOLD:
            direction = 'improving'
        elif best_slope < -TREND_THRESHOLD:
            direction = 'declining'
        else:
            direction = 'stable'

        summary[place_type] = {
            'visit_count': traj.visit_count,
            'dominant_trend': best_dim,
            'trend_slope': round(best_slope, 4),
            'trend_direction': direction,
            'volatility': round(traj.volatility, 4),
        }

    return summary
