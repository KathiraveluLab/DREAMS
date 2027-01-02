"""Build privacy-conscious, place-type summaries from stored post documents."""

import math
from datetime import datetime
from typing import Any, Dict, Iterable, List, Optional

from dreams_app.core.extra.place_emotion_signature import (
    CHIME_DIMENSIONS,
    build_place_signature,
    get_dominant_chime_dimension,
)
from dreams_app.core.extra.proximity_trajectory import (
    TREND_THRESHOLD,
    PlaceVisit,
    build_place_trajectories,
)


def _parse_timestamp(value: Any) -> Optional[datetime]:
    if isinstance(value, datetime):
        return value
    if isinstance(value, str):
        try:
            return datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
    return None


def _describe_trends(slopes: Dict[str, float]) -> List[Dict[str, Any]]:
    """Return the largest rise and the largest fall, without changes too small to matter.

    The CHIME scores of a post add up to 1, so when one falls another rises.
    Reporting only the largest rise would hide every decline.
    """
    rising = max(slopes, key=slopes.get)
    falling = min(slopes, key=slopes.get)

    trends = []
    if slopes[rising] > TREND_THRESHOLD:
        trends.append({
            "dimension": rising,
            "direction": "increasing",
            "slope": round(slopes[rising], 4),
        })
    if slopes[falling] < -TREND_THRESHOLD:
        trends.append({
            "dimension": falling,
            "direction": "decreasing",
            "slope": round(slopes[falling], 4),
        })
    return trends


def build_location_trend_summaries(
    posts: Iterable[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Aggregate complete CHIME score distributions by stored place type.

    Posts without a usable place type, timestamp, or complete CHIME score
    distribution are excluded. The returned summaries contain no coordinates,
    addresses, place names, captions, or image paths.
    """
    visits: List[PlaceVisit] = []
    for post in posts:
        location = post.get("location")
        if not isinstance(location, dict):
            continue

        # Current enrichment stores the OSM type in place_category. The
        # place_type fallback supports records using the documented field name,
        # and places OSM types only as "yes" (a building of unrecorded kind).
        place_type = location.get("place_category")
        if not isinstance(place_type, str) or place_type.strip() in ("", "yes"):
            place_type = location.get("place_type")
        if not isinstance(place_type, str) or not place_type.strip():
            continue

        timestamp = _parse_timestamp(post.get("timestamp"))
        if timestamp is None:
            continue

        chime_analysis = post.get("chime_analysis")
        if not isinstance(chime_analysis, dict):
            continue
        chime = chime_analysis.get("scores")
        if not isinstance(chime, dict):
            continue

        scores: Dict[str, float] = {}
        for dimension in CHIME_DIMENSIONS:
            value = chime.get(dimension)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or not 0.0 <= value <= 1.0
            ):
                break
            scores[dimension] = float(value)
        else:
            visits.append(
                PlaceVisit(
                    place_type=place_type.strip(),
                    timestamp=timestamp,
                    chime=scores,
                )
            )

    trajectories = build_place_trajectories(visits)
    results: List[Dict[str, Any]] = []

    for place_type, trajectory in trajectories.items():
        signature = build_place_signature(
            place_type,
            [visit.chime for visit in trajectory.visits],
        )
        dominant_dimension, dominant_score = get_dominant_chime_dimension(signature)

        # None means there are too few visits to tell; an empty list means no clear change.
        trends = None
        if trajectory.has_distinct_visit_times:
            trends = _describe_trends(trajectory.trend)

        results.append({
            "place_type": place_type,
            "visit_count": trajectory.visit_count,
            "average_chime_scores": {
                dimension: round(score, 4)
                for dimension, score in signature.chime_vector.items()
            },
            "highest_average_dimension": dominant_dimension,
            "highest_average_score": round(dominant_score, 4),
            "trends": trends,
            "distinct_time_count": trajectory.distinct_time_count,
        })

    return sorted(results, key=lambda item: (-item["visit_count"], item["place_type"].casefold()))
