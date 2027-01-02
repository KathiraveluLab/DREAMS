"""Multi-dimensional proximity calculator for location-based analysis.

Implements the proximity calculation framework defined in TEST_PLAN.md,
extending basic geographic distance with categorical, linguistic, and
cultural similarity dimensions.

The default categorical and linguistic scores are exact-match plus a small
hand-picked related-pair table. Passing ``graded=True`` opts in to the
taxonomy-based place-type and language-family scores defined below.
"""

import math
from typing import Dict, List, Optional, Set, Tuple


# Categorical proximity mapping based on place type relationships
# Stored as sorted tuples to avoid redundancy
CATEGORY_RELATIONSHIPS = {
    ('clinic', 'hospital'): 0.5,
    ('church', 'temple'): 0.5,
    ('cafe', 'restaurant'): 0.5,
}


def categorical_proximity(type1: str, type2: str, graded: bool = False) -> float:
    """Calculate categorical proximity between two place types.
    
    Returns 1.0 for identical types, 0.5 for related types (e.g., hospital/clinic),
    and 0.0 for unrelated types.
    
    Args:
        type1: Place type of first location (e.g., 'church', 'hospital')
        type2: Place type of second location
        graded: When True, use the opt-in place-family taxonomy
                (:func:`graded_categorical_proximity`) instead of the legacy
                pair table.
        
    Returns:
        Proximity score between 0.0 and 1.0
        
    Examples:
        >>> categorical_proximity('church', 'church')
        1.0
        >>> categorical_proximity('hospital', 'clinic')
        0.5
        >>> categorical_proximity('church', 'restaurant')
        0.0
        >>> categorical_proximity('church', 'mosque')
        0.0
        >>> categorical_proximity('church', 'mosque', graded=True)
        0.75
    """
    if not type1 or not type2 or not type1.strip() or not type2.strip():
        return 0.0

    if graded:
        return graded_categorical_proximity(type1, type2)
        
    type1_lower = type1.lower().strip()
    type2_lower = type2.lower().strip()
    
    if type1_lower == type2_lower:
        return 1.0
    
    # Normalize pair to sorted tuple for symmetric lookup
    pair = tuple(sorted([type1_lower, type2_lower]))
    return CATEGORY_RELATIONSHIPS.get(pair, 0.0)


def linguistic_similarity(language1: str, language2: str, graded: bool = False) -> float:
    """Calculate linguistic similarity between two languages.
    
    Returns 1.0 if languages match, 0.0 otherwise. With ``graded=True``, uses
    the opt-in language-family table (:func:`graded_linguistic_similarity`),
    e.g. Spanish/Portuguese = 0.7.
    
    Args:
        language1: Language code or name (e.g., 'english', 'portuguese')
        language2: Language code or name
        graded: When True, score related languages by family and branch.
        
    Returns:
        Similarity score between 0.0 and 1.0
        
    Examples:
        >>> linguistic_similarity('portuguese', 'portuguese')
        1.0
        >>> linguistic_similarity('english', 'spanish')
        0.0
        >>> linguistic_similarity('spanish', 'portuguese', graded=True)
        0.7
    """
    if not language1 or not language2 or not language1.strip() or not language2.strip():
        return 0.0

    if graded:
        return graded_linguistic_similarity(language1, language2)
        
    return 1.0 if language1.lower().strip() == language2.lower().strip() else 0.0


def cultural_similarity(tags1: List[str], tags2: List[str]) -> float:
    """Calculate cultural similarity using Jaccard index on cultural tags.
    
    Jaccard index = |intersection| / |union|
    
    Args:
        tags1: List of cultural tags for first location (e.g., ['european', 'catholic'])
        tags2: List of cultural tags for second location
        
    Returns:
        Jaccard similarity score between 0.0 and 1.0
        
    Examples:
        >>> cultural_similarity(['european', 'catholic'], ['european', 'traditional'])
        0.333...  # 1 common / 3 total unique
        >>> cultural_similarity(['a', 'b'], ['a', 'b'])
        1.0
        >>> cultural_similarity(['a'], ['b'])
        0.0
    """
    if not tags1 and not tags2:
        return 1.0  # Both empty = identical
    if not tags1 or not tags2:
        return 0.0  # One empty = no similarity
        
    set1: Set[str] = {tag.strip().lower() for tag in tags1 if tag and tag.strip()}
    set2: Set[str] = {tag.strip().lower() for tag in tags2 if tag and tag.strip()}
    
    if not set1 and not set2:
        return 1.0
    if not set1 or not set2:
        return 0.0
        
    intersection = set1 & set2
    union = set1 | set2
    
    return len(intersection) / len(union) if union else 0.0


# ---------------------------------------------------------------------------
# Graded proximity (opt-in)
# ---------------------------------------------------------------------------

SAME_PLACE_TYPE_SCORE = 1.0
SAME_PLACE_SUBFAMILY_SCORE = 0.75
SAME_PLACE_FAMILY_SCORE = 0.5

SAME_LANGUAGE_SCORE = 1.0
SAME_LANGUAGE_BRANCH_SCORE = 0.7
SAME_LANGUAGE_FAMILY_SCORE = 0.3

# Small place-type taxonomy used by graded_categorical_proximity:
# family -> subfamily -> place types. The family captures the broad setting
# (faith, outdoor, food and drink, ...) and the subfamily separates closely
# related types (e.g. park/garden vs beach/lake).
PLACE_FAMILIES: Dict[str, Dict[str, Tuple[str, ...]]] = {
    "faith": {
        "worship": (
            "church", "cathedral", "chapel", "abbey", "mosque", "temple",
            "synagogue", "shrine", "place_of_worship",
        ),
    },
    "outdoor": {
        "green_space": ("park", "garden", "playground", "plaza"),
        "water": (
            "beach", "lake", "river", "creek", "ocean", "lagoon",
            "waterfall", "swamp",
        ),
        "wilderness": (
            "forest", "mountain", "trail", "glacier", "valley",
            "snowfield", "field",
        ),
    },
    "food_drink": {
        "meals": ("restaurant", "diner", "bistro"),
        "drinks": ("cafe", "coffee_shop", "bar", "pub"),
        "food_shop": ("bakery", "grocery", "supermarket", "market"),
    },
    "health": {
        "care": (
            "hospital", "hospital_room", "clinic", "doctor", "dentist",
            "nursing_home", "operating_room", "waiting_room",
        ),
        "pharmacy": ("pharmacy", "drugstore"),
        "fitness": (
            "gym", "gymnasium", "fitness_center", "yoga_studio",
            "sports_center",
        ),
    },
    "education": {
        "schools": (
            "school", "high_school", "elementary_school", "university",
            "college", "kindergarten",
        ),
        "learning": ("library", "classroom", "lecture_room"),
    },
    "culture": {
        "arts": ("museum", "art_gallery", "theater", "cinema", "concert_hall"),
        "heritage": ("monument", "historic_site", "memorial"),
    },
    "community": {
        "centers": (
            "community_center", "recreation_center", "recreation_room",
            "youth_center", "meeting_hall", "conference_room",
        ),
    },
    "residential": {
        "housing": (
            "house", "home", "apartment", "apartment_building",
            "residential_neighborhood", "dormitory", "dorm_room", "yard",
        ),
        "temporary": (
            "hotel", "motel", "hostel", "youth_hostel", "shelter",
            "tent", "campsite",
        ),
    },
    "work": {
        "office": ("office", "workplace", "coworking_space"),
    },
    "finance": {
        "banking": ("bank", "credit_union", "atm"),
    },
    "retail": {
        "shops": ("shop", "store", "mall", "boutique"),
        "services": ("laundromat", "salon", "barber"),
    },
}

# The six DREAMS scene categories mapped to the family they belong to.
# A category matches any place type in its family at SAME_PLACE_FAMILY_SCORE.
PLACE_CATEGORY_FAMILIES: Dict[str, str] = {
    "clinical_or_institutional": "health",
    "faith_community": "faith",
    "recovery_support": "community",
    "residential_or_transitional": "residential",
    "shelter_or_dropin": "residential",
    "outdoor_or_wilderness": "outdoor",
}

# Small language lineage table used by graded_linguistic_similarity:
# family -> branch -> languages.
LANGUAGE_FAMILIES: Dict[str, Dict[str, Tuple[str, ...]]] = {
    "indo_european": {
        "romance": (
            "spanish", "portuguese", "french", "italian", "romanian", "catalan",
        ),
        "germanic": (
            "english", "german", "dutch", "swedish", "norwegian", "danish",
        ),
        "slavic": ("russian", "ukrainian", "polish", "czech"),
        "indo_aryan": ("hindi", "bengali", "urdu", "punjabi"),
    },
    "sino_tibetan": {
        "sinitic": ("mandarin", "cantonese"),
    },
    "afro_asiatic": {
        "semitic": ("arabic", "hebrew"),
    },
    "dravidian": {
        "south_dravidian": ("tamil", "malayalam"),
        "south_central_dravidian": ("telugu", "kannada"),
    },
    "eskimo_aleut": {
        "yupik": ("yupik",),
        "inuit": ("inupiaq", "inuktitut"),
    },
    "austronesian": {
        "malayo_polynesian": ("tagalog", "indonesian", "malay"),
    },
}

# ISO 639-1 codes and common aliases resolved before taxonomy lookup.
LANGUAGE_ALIASES: Dict[str, str] = {
    "en": "english",
    "es": "spanish",
    "pt": "portuguese",
    "fr": "french",
    "it": "italian",
    "ro": "romanian",
    "ca": "catalan",
    "de": "german",
    "nl": "dutch",
    "sv": "swedish",
    "no": "norwegian",
    "da": "danish",
    "ru": "russian",
    "uk": "ukrainian",
    "pl": "polish",
    "cs": "czech",
    "hi": "hindi",
    "bn": "bengali",
    "ur": "urdu",
    "pa": "punjabi",
    "zh": "mandarin",
    "zh_cn": "mandarin",
    "cmn": "mandarin",
    "chinese": "mandarin",
    "yue": "cantonese",
    "ar": "arabic",
    "he": "hebrew",
    "ta": "tamil",
    "ml": "malayalam",
    "te": "telugu",
    "kn": "kannada",
    "esu": "yupik",
    "central_alaskan_yupik": "yupik",
    "ik": "inupiaq",
    "iñupiaq": "inupiaq",
    "inupiat": "inupiaq",
    "iu": "inuktitut",
    "tl": "tagalog",
    "fil": "tagalog",
    "id": "indonesian",
    "ms": "malay",
}


def _normalize_place_type(place_type: str) -> str:
    return place_type.strip().lower().replace(" ", "_").replace("-", "_")


def _normalize_language(language: str) -> str:
    normalized = language.strip().lower().replace(" ", "_").replace("-", "_")
    return normalized.replace("'", "").replace("’", "")


def _build_place_index() -> Dict[str, Tuple[str, Optional[str]]]:
    index: Dict[str, Tuple[str, Optional[str]]] = {}
    for family, subfamilies in PLACE_FAMILIES.items():
        for subfamily, place_types in subfamilies.items():
            for place_type in place_types:
                if place_type in index:
                    raise ValueError(f"Duplicate place type in taxonomy: {place_type}")
                index[place_type] = (family, subfamily)
    for category, family in PLACE_CATEGORY_FAMILIES.items():
        if category in index:
            raise ValueError(f"Duplicate place category in taxonomy: {category}")
        if family not in PLACE_FAMILIES:
            raise ValueError(f"Unknown family for place category: {category}")
        index[category] = (family, None)
    return index


def _build_language_index() -> Dict[str, Tuple[str, str]]:
    index: Dict[str, Tuple[str, str]] = {}
    for family, branches in LANGUAGE_FAMILIES.items():
        for branch, languages in branches.items():
            for language in languages:
                if language in index:
                    raise ValueError(f"Duplicate language in taxonomy: {language}")
                index[language] = (family, branch)
    return index


PLACE_INDEX: Dict[str, Tuple[str, Optional[str]]] = _build_place_index()
LANGUAGE_INDEX: Dict[str, Tuple[str, str]] = _build_language_index()


def graded_categorical_proximity(type1: str, type2: str) -> float:
    """Calculate graded place-type proximity from the opt-in place taxonomy.

    Types are grouped into families and subfamilies in :data:`PLACE_FAMILIES`;
    DREAMS scene categories in :data:`PLACE_CATEGORY_FAMILIES` match any type
    in their family.

    Scores:
        1.0  same type (case/whitespace/hyphen insensitive)
        0.75 same family and subfamily (e.g. church/mosque, park/garden)
        0.5  same family, different or unspecified subfamily (e.g. park/beach,
             faith_community/church)
        0.0  different families, or a type missing from the taxonomy

    Unknown types still match themselves at 1.0 and score 0.0 against
    everything else.

    Args:
        type1: Place type, DREAMS category, or OSM place type
        type2: Place type, DREAMS category, or OSM place type

    Returns:
        Proximity score between 0.0 and 1.0

    Examples:
        >>> graded_categorical_proximity('church', 'mosque')
        0.75
        >>> graded_categorical_proximity('park', 'beach')
        0.5
        >>> graded_categorical_proximity('church', 'restaurant')
        0.0
    """
    if not type1 or not type2 or not type1.strip() or not type2.strip():
        return 0.0

    normalized1 = _normalize_place_type(type1)
    normalized2 = _normalize_place_type(type2)
    if normalized1 == normalized2:
        return SAME_PLACE_TYPE_SCORE

    entry1 = PLACE_INDEX.get(normalized1)
    entry2 = PLACE_INDEX.get(normalized2)
    if entry1 is None or entry2 is None:
        return 0.0
    if entry1[0] != entry2[0]:
        return 0.0
    if entry1[1] is not None and entry1[1] == entry2[1]:
        return SAME_PLACE_SUBFAMILY_SCORE
    return SAME_PLACE_FAMILY_SCORE


def graded_linguistic_similarity(language1: str, language2: str) -> float:
    """Calculate graded language similarity from language families and branches.

    Languages are grouped by family and branch in :data:`LANGUAGE_FAMILIES`;
    ISO 639-1 codes and common aliases are resolved through
    :data:`LANGUAGE_ALIASES`.

    Scores:
        1.0  same language (after normalization/alias resolution)
        0.7  same branch (e.g. Spanish/Portuguese, English/German)
        0.3  same family, different branch (e.g. English/Spanish)
        0.0  different families, or a language missing from the taxonomy

    Unknown languages still match themselves at 1.0 and score 0.0 against
    everything else.

    Args:
        language1: Language name or code (e.g. 'spanish', 'es')
        language2: Language name or code

    Returns:
        Similarity score between 0.0 and 1.0

    Examples:
        >>> graded_linguistic_similarity('spanish', 'portuguese')
        0.7
        >>> graded_linguistic_similarity('english', 'spanish')
        0.3
        >>> graded_linguistic_similarity('english', 'mandarin')
        0.0
    """
    if not language1 or not language2 or not language1.strip() or not language2.strip():
        return 0.0

    normalized1 = _normalize_language(language1)
    normalized2 = _normalize_language(language2)
    language1 = LANGUAGE_ALIASES.get(normalized1, normalized1)
    language2 = LANGUAGE_ALIASES.get(normalized2, normalized2)
    if language1 == language2:
        return SAME_LANGUAGE_SCORE

    entry1 = LANGUAGE_INDEX.get(language1)
    entry2 = LANGUAGE_INDEX.get(language2)
    if entry1 is None or entry2 is None:
        return 0.0
    if entry1[0] != entry2[0]:
        return 0.0
    if entry1[1] == entry2[1]:
        return SAME_LANGUAGE_BRANCH_SCORE
    return SAME_LANGUAGE_FAMILY_SCORE


def _has_text(value: Optional[str]) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _has_tags(tags: Optional[List[str]]) -> bool:
    return bool(tags) and any(_has_text(tag) for tag in tags)


def composite_proximity(
    place1: Dict,
    place2: Dict,
    weights: Dict[str, float] = None,
    graded: bool = False
) -> float:
    """Calculate composite proximity using weighted sum of all dimensions.
    
    Combines geographic, categorical, linguistic, and cultural proximity
    into a single score.
    
    Args:
        place1: First location dict with keys: 'type', 'language', 'cultural_tags', 'geo_proximity'
        place2: Second location dict with same structure. If both places have a
                'geo_proximity', their mean is used, so the result does not
                depend on the order of the arguments.
        weights: Optional weight dict with keys: 'geo', 'cat', 'ling', 'cult'
                 Defaults to α=0.3, β=0.4, γ=0.15, δ=0.15 from TEST_PLAN
                 Missing keys will use default values.
        graded: When True, use the opt-in graded place-type and
                language-family scores for the categorical and linguistic
                dimensions. Defaults to False (legacy behavior).
                 
    Returns:
        Composite proximity score between 0.0 and 1.0

    Missing data: a dimension takes part only if both places have a value for it
    ('geo_proximity' on either place counts). Whitespace-only values count as
    missing. Missing dimensions are left out and the weights are renormalised
    over the rest. If no dimension is known, the score is 0.0.
        
    Examples:
        >>> p1 = {'type': 'church', 'language': 'english', 'cultural_tags': ['christian']}
        >>> p2 = {'type': 'church', 'language': 'english', 'cultural_tags': ['christian']}
        >>> composite_proximity(p1, p2)  # Perfect match
        1.0
    """
    default_weights = {'geo': 0.3, 'cat': 0.4, 'ling': 0.15, 'cult': 0.15}
    weights = {**default_weights, **(weights or {})}
    
    # Only the dimensions both places have data for take part (TEST_PLAN PC-EC-003,
    # "use available dimensions"). A missing value is unknown, not similar or different.
    scores: Dict[str, float] = {}

    # Geographic proximity from the pre-calculated values. Use both places so the
    # score does not depend on which one is passed first.
    geo_values = [
        p['geo_proximity'] for p in (place1, place2)
        if p.get('geo_proximity') is not None
    ]
    if geo_values:
        scores['geo'] = sum(geo_values) / len(geo_values)

    if _has_text(place1.get('type')) and _has_text(place2.get('type')):
        scores['cat'] = categorical_proximity(
            place1['type'], place2['type'], graded=graded
        )

    if _has_text(place1.get('language')) and _has_text(place2.get('language')):
        scores['ling'] = linguistic_similarity(
            place1['language'], place2['language'], graded=graded
        )

    if _has_tags(place1.get('cultural_tags')) and _has_tags(place2.get('cultural_tags')):
        scores['cult'] = cultural_similarity(place1['cultural_tags'], place2['cultural_tags'])

    # Weighted sum, renormalised over the dimensions that are present
    total_weight = sum(weights[name] for name in scores)
    if total_weight == 0:
        return 0.0

    return sum(weights[name] * score for name, score in scores.items()) / total_weight


def normalize_geographic_distance(distance_km: float, max_distance_km: float = 500.0) -> float:
    """Normalize geographic distance to [0, 1] proximity score.
    
    Uses exponential decay: proximity = exp(-distance / scale)
    where scale = max_distance_km / 3 (so max_distance → ~0.05 proximity)
    
    Args:
        distance_km: Distance in kilometers
        max_distance_km: Maximum meaningful distance (default 500 km)
        
    Returns:
        Proximity score between 0.0 and 1.0 (1.0 = same location)
        
    Examples:
        >>> normalize_geographic_distance(0.0)
        1.0
        >>> normalize_geographic_distance(500.0)  # doctest: +ELLIPSIS
        0.04...
    """
    if distance_km < 0:
        raise ValueError("Distance cannot be negative")
        
    if max_distance_km <= 0:
        raise ValueError("max_distance_km must be greater than zero")
    scale = max_distance_km / 3.0
    return math.exp(-distance_km / scale)


def cluster_places_dbscan(
    places: List[Dict],
    eps: float = 0.4,
    min_samples: int = 2,
    weights: Dict[str, float] = None,
    graded: bool = False,
) -> List[int]:
    """Cluster places using density-based clustering (DBSCAN) over composite proximity.

    Constructs a precomputed pairwise distance matrix D_ij = 1.0 - P_composite(L_i, L_j)
    and groups locations into socio-cultural micro-environments without requiring a
    pre-specified cluster count. Noise points receive label -1.

    Args:
        places: List of place dicts accepted by composite_proximity.
        eps: Maximum composite distance (1 - proximity) between neighbor places.
        min_samples: Minimum number of places required to form a dense region.
        weights: Optional dimension weights passed to composite_proximity.
        graded: When True, pass graded=True to composite_proximity.

    Returns:
        List of integer cluster labels (one per place in input order; -1 for noise).
    """
    if eps <= 0:
        raise ValueError("eps must be greater than zero")
    if min_samples < 1:
        raise ValueError("min_samples must be at least 1")
    n = len(places)
    if n == 0:
        return []

    dist_matrix: List[List[float]] = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            prox = composite_proximity(
                places[i], places[j], weights=weights, graded=graded
            )
            dist = max(0.0, 1.0 - prox)
            dist_matrix[i][j] = dist
            dist_matrix[j][i] = dist

    try:
        import numpy as np
        from sklearn.cluster import DBSCAN

        clustering = DBSCAN(eps=eps, min_samples=min_samples, metric="precomputed")
        labels = clustering.fit_predict(np.asarray(dist_matrix, dtype=float))
        return [int(lbl) for lbl in labels]
    except ImportError:
        neighbors = [
            [j for j in range(n) if dist_matrix[i][j] <= eps]
            for i in range(n)
        ]
        core_points = {i for i in range(n) if len(neighbors[i]) >= min_samples}
        labels = [-1] * n
        cluster_id = 0
        visited: Set[int] = set()

        for i in range(n):
            if i in visited or i not in core_points:
                continue
            visited.add(i)
            labels[i] = cluster_id
            queue = list(neighbors[i])
            idx = 0
            while idx < len(queue):
                q = queue[idx]
                idx += 1
                if q not in visited:
                    visited.add(q)
                    if q in core_points:
                        for nb in neighbors[q]:
                            if nb not in queue:
                                queue.append(nb)
                if labels[q] == -1:
                    labels[q] = cluster_id
            cluster_id += 1
        return labels

