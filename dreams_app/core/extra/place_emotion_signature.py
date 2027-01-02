from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import math
import numbers


CHIME_DIMENSIONS = ['Connectedness', 'Hope', 'Identity', 'Meaning', 'Empowerment']


@dataclass
class PlaceEmotionSignature:
    """
    Mean CHIME profile for a location type across all visits.

    place_type  : category label, e.g. 'church', 'park'
    chime_vector: mean score per CHIME dimension
    visit_count : number of visits used to build the profile
    volatility  : RMS std-dev across dimensions (low = emotionally stable place)
    """
    place_type: str
    chime_vector: Dict[str, float]
    visit_count: int = 0
    volatility: float = 0.0


def _to_finite_float(value) -> Optional[float]:
    """Return a finite float for real numbers (including NumPy scalars), else None."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        return None
    score = float(value)
    return score if math.isfinite(score) else None


def _safe_score(value) -> float:
    """Return a finite float score, defaulting invalid or non-finite values to 0.0."""
    score = _to_finite_float(value)
    return score if score is not None else 0.0


def build_place_signature(
    place_type: str,
    chime_results: List[Dict[str, float]]
) -> PlaceEmotionSignature:
    """
    Aggregate per-visit CHIME dicts into a single PlaceEmotionSignature.

    Visits without any valid finite CHIME dimension score are skipped.
    Missing or non-numeric dimensions in partial visits default to 0.0.
    Volatility is the RMS of per-dimension population std-devs.
    """
    valid_results = [
        r for r in (chime_results or [])
        if isinstance(r, dict)
        and any(_to_finite_float(r.get(dim)) is not None for dim in CHIME_DIMENSIONS)
    ]
    if not valid_results:
        return PlaceEmotionSignature(
            place_type=place_type,
            chime_vector={dim: 0.0 for dim in CHIME_DIMENSIONS},
            visit_count=0,
            volatility=0.0
        )

    n = len(valid_results)

    mean_vector = {
        dim: sum(_safe_score(r.get(dim)) for r in valid_results) / n
        for dim in CHIME_DIMENSIONS
    }

    total_variance = sum(
        sum((_safe_score(r.get(dim)) - mean_vector[dim]) ** 2 for r in valid_results) / n
        for dim in CHIME_DIMENSIONS
    )
    volatility = math.sqrt(total_variance / len(CHIME_DIMENSIONS))

    return PlaceEmotionSignature(
        place_type=place_type,
        chime_vector=mean_vector,
        visit_count=n,
        volatility=volatility
    )


def chime_proximity(
    sig_a: PlaceEmotionSignature,
    sig_b: PlaceEmotionSignature,
    min_visits: int = 1
) -> float:
    """
    Cosine similarity between two place-type CHIME vectors.

    Returns 0.5 when either signature has fewer than min_visits
    (not enough data to be confident either way).
    """
    if sig_a.visit_count < min_visits or sig_b.visit_count < min_visits:
        return 0.5

    vec_a = [_safe_score(sig_a.chime_vector.get(d)) for d in CHIME_DIMENSIONS]
    vec_b = [_safe_score(sig_b.chime_vector.get(d)) for d in CHIME_DIMENSIONS]

    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    mag_a = math.hypot(*vec_a)
    mag_b = math.hypot(*vec_b)

    if mag_a == 0 or mag_b == 0:
        return 0.0

    return max(-1.0, min(1.0, dot / (mag_a * mag_b)))


def detect_recovery_anchors(
    signatures: Dict[str, PlaceEmotionSignature],
    anchor_dimensions: List[str] = None,
    threshold: float = 0.6,
    min_visits: int = 2
) -> List[Tuple[str, float, str]]:
    """
    Return place types that consistently trigger recovery-relevant CHIME dimensions.

    anchor_score = best_dimension_score * (1 - volatility)
    High score + low volatility = stable recovery anchor.

    Returns list of (place_type, anchor_score, dominant_dimension)
    sorted by anchor_score descending.
    """
    if anchor_dimensions is None:
        anchor_dimensions = ['Hope', 'Connectedness']
    if not anchor_dimensions:
        return []

    anchors = []
    for place_type, sig in signatures.items():
        if sig.visit_count < min_visits:
            continue

        volatility = _to_finite_float(sig.volatility)
        if volatility is None:
            continue

        best_dim = max(anchor_dimensions, key=lambda d: _safe_score(sig.chime_vector.get(d)))
        best_score = _safe_score(sig.chime_vector.get(best_dim))
        anchor_score = best_score * max(0.0, 1.0 - volatility)

        if anchor_score >= threshold:
            anchors.append((place_type, anchor_score, best_dim))

    return sorted(anchors, key=lambda x: x[1], reverse=True)


def get_dominant_chime_dimension(sig: PlaceEmotionSignature) -> Tuple[str, float]:
    """Return (dimension_name, score) for the highest-scoring CHIME dimension."""
    if not sig.chime_vector:
        return ('None', 0.0)
    best_dim = max(sig.chime_vector, key=lambda d: _safe_score(sig.chime_vector.get(d)))
    return (best_dim, _safe_score(sig.chime_vector.get(best_dim)))
