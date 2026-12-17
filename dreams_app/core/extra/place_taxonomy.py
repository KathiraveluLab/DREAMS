"""Graded place-type and language proximity from small hierarchies (prototype).

``proximity_calculator.categorical_proximity`` knows three related pairs and
scores everything else 0.0, and ``linguistic_similarity`` is an exact match.
This module grades both by how much of a hierarchy two values share, so that
"a church and a mosque" are closer than "a church and a park", and Portuguese
is closer to Spanish than to English.

Place hierarchy (depth in brackets)::

    DREAMS category [1]    faith_community
    place type      [2]      church
    Places365 label [3]        church/indoor, church/outdoor

The categories and labels come from :data:`place_categories.CATEGORY_MAPPING`
(the classifier's own mapping), so ``scene_type`` values and the raw
``scene_raw_top3`` labels can be compared directly.  A few everyday place types
that the classifier does not map (restaurant, cafe, school, ...) are added in
:data:`EXTRA_PLACE_TYPES`.

Similarity is the Wu-Palmer measure on these paths::

    sim(a, b) = 2 * depth(common ancestor) / (depth(a) + depth(b))

which gives 1.0 for the same type, 0.5 for two types in the same category
(matching the 0.5 that ``categorical_proximity`` uses for related types) and
0.0 for types in different categories.  Values that are not in a hierarchy
fall back to an exact, case-insensitive match.
"""

from typing import Dict, Optional, Tuple

from .place_categories import CATEGORY_MAPPING

Path = Tuple[str, ...]

# Everyday place types that the Places365 mapping does not cover, with the
# category each belongs to.  New categories here are for proximity only; they
# do not change the classifier's VALID_SCENE_TYPES.
EXTRA_PLACE_TYPES: Dict[str, str] = {
    "restaurant": "food_and_drink",
    "cafe": "food_and_drink",
    "coffee_shop": "food_and_drink",
    "bar": "food_and_drink",
    "cafeteria": "food_and_drink",
    "school": "education",
    "university": "education",
    "museum": "culture_and_leisure",
    "library": "culture_and_leisure",
    "art_gallery": "culture_and_leisure",
    "temple": "faith_community",
    "mosque": "faith_community",
    "synagogue": "faith_community",
    "cathedral": "faith_community",
}

# Language lineages, from family to language.  Kept deliberately small: enough
# to show the idea and to cover languages likely to appear in DREAMS data.
LANGUAGE_LINEAGES: Dict[str, Path] = {
    "english": ("indo-european", "germanic", "english"),
    "german": ("indo-european", "germanic", "german"),
    "dutch": ("indo-european", "germanic", "dutch"),
    "swedish": ("indo-european", "germanic", "swedish"),
    "portuguese": ("indo-european", "romance", "portuguese"),
    "spanish": ("indo-european", "romance", "spanish"),
    "french": ("indo-european", "romance", "french"),
    "italian": ("indo-european", "romance", "italian"),
    "romanian": ("indo-european", "romance", "romanian"),
    "russian": ("indo-european", "slavic", "russian"),
    "ukrainian": ("indo-european", "slavic", "ukrainian"),
    "polish": ("indo-european", "slavic", "polish"),
    "hindi": ("indo-european", "indo-aryan", "hindi"),
    "bengali": ("indo-european", "indo-aryan", "bengali"),
    "sinhala": ("indo-european", "indo-aryan", "sinhala"),
    "tamil": ("dravidian", "south-dravidian", "tamil"),
    "malayalam": ("dravidian", "south-dravidian", "malayalam"),
    "telugu": ("dravidian", "south-central-dravidian", "telugu"),
    "mandarin": ("sino-tibetan", "sinitic", "mandarin"),
    "cantonese": ("sino-tibetan", "sinitic", "cantonese"),
    "arabic": ("afro-asiatic", "semitic", "arabic"),
    "hebrew": ("afro-asiatic", "semitic", "hebrew"),
    "yupik": ("eskimo-aleut", "yupik", "yupik"),
    "inupiaq": ("eskimo-aleut", "inuit", "inupiaq"),
}

LANGUAGE_ALIASES: Dict[str, str] = {
    "en": "english", "de": "german", "nl": "dutch", "sv": "swedish",
    "pt": "portuguese", "es": "spanish", "fr": "french", "it": "italian",
    "ro": "romanian", "ru": "russian", "uk": "ukrainian", "pl": "polish",
    "hi": "hindi", "bn": "bengali", "si": "sinhala", "ta": "tamil",
    "ml": "malayalam", "te": "telugu", "zh": "mandarin", "chinese": "mandarin",
    "yue": "cantonese", "ar": "arabic", "he": "hebrew", "ik": "inupiaq",
}


def _normalize(value: str) -> str:
    return value.strip().lower().replace(" ", "_").replace("-", "_")


def _build_place_paths() -> Dict[str, Path]:
    paths: Dict[str, Path] = {}
    for label, category in CATEGORY_MAPPING.items():
        place_type = label.split("/")[0]
        paths.setdefault(category, (category,))
        paths.setdefault(place_type, (category, place_type))
        if label != place_type:
            paths[label] = (category, place_type, label)
    for place_type, category in EXTRA_PLACE_TYPES.items():
        paths.setdefault(category, (category,))
        paths.setdefault(place_type, (category, place_type))
    return paths


PLACE_PATHS: Dict[str, Path] = _build_place_paths()


def place_path(place: str) -> Optional[Path]:
    """Return the hierarchy path of a place type, category or Places365 label.

    >>> place_path('church/indoor')
    ('faith_community', 'church', 'church/indoor')
    >>> place_path('faith_community')
    ('faith_community',)
    >>> place_path('spaceport') is None
    True
    """
    if not place:
        return None
    key = place.strip().lower()
    return PLACE_PATHS.get(key) or PLACE_PATHS.get(_normalize(key))


def language_path(language: str) -> Optional[Path]:
    """Return the lineage of a language name or ISO 639-1 code, if known."""
    if not language:
        return None
    key = _normalize(language)
    return LANGUAGE_LINEAGES.get(LANGUAGE_ALIASES.get(key, key))


def wu_palmer(path1: Path, path2: Path) -> float:
    """Wu-Palmer similarity of two root-to-node paths (the root itself is implicit)."""
    shared = 0
    for a, b in zip(path1, path2):
        if a != b:
            break
        shared += 1
    return 2.0 * shared / (len(path1) + len(path2))


def _graded(value1: str, value2: str, lookup) -> float:
    if not value1 or not value2:
        return 0.0
    path1, path2 = lookup(value1), lookup(value2)
    if path1 is None or path2 is None:
        return 1.0 if _normalize(value1) == _normalize(value2) else 0.0
    return wu_palmer(path1, path2)


def taxonomic_place_proximity(place1: str, place2: str) -> float:
    """Graded proximity of two place types, categories or Places365 labels.

    >>> taxonomic_place_proximity('church', 'church')
    1.0
    >>> taxonomic_place_proximity('church', 'mosque')
    0.5
    >>> round(taxonomic_place_proximity('church/indoor', 'church'), 3)
    0.8
    >>> taxonomic_place_proximity('church', 'park')
    0.0
    """
    return _graded(place1, place2, place_path)


def language_family_similarity(language1: str, language2: str) -> float:
    """Graded similarity of two languages by shared lineage.

    >>> round(language_family_similarity('portuguese', 'es'), 3)
    0.667
    >>> round(language_family_similarity('english', 'spanish'), 3)
    0.333
    >>> language_family_similarity('english', 'tamil')
    0.0
    """
    return _graded(language1, language2, language_path)
