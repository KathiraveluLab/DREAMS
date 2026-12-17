"""Places365 scene labels and the DREAMS scene categories they map to.

Kept free of heavy imports (torch, torchvision) so that analysis code such as
:mod:`dreams_app.core.extra.place_taxonomy` can use the mapping without loading
the classifier model.
"""

# The 6 DREAMS scene categories
VALID_SCENE_TYPES = {
    "clinical_or_institutional",
    "faith_community",
    "recovery_support",
    "residential_or_transitional",
    "shelter_or_dropin",
    "outdoor_or_wilderness",
}

# Mapping from raw Places365 labels to DREAMS categories.
# Labels not present here will not contribute to any category.
CATEGORY_MAPPING = {
    # clinical_or_institutional
    "hospital": "clinical_or_institutional",
    "hospital_room": "clinical_or_institutional",
    "clinic": "clinical_or_institutional",
    "pharmacy": "clinical_or_institutional",
    "dentists_office": "clinical_or_institutional",
    "operating_room": "clinical_or_institutional",
    "waiting_room": "clinical_or_institutional",
    "laboratory": "clinical_or_institutional",
    "nursing_home": "clinical_or_institutional",

    # faith_community
    "church/indoor": "faith_community",
    "church/outdoor": "faith_community",
    "mosque/indoor": "faith_community",
    "mosque/outdoor": "faith_community",
    "temple/east_asia": "faith_community",
    "temple/south_asia": "faith_community",
    "synagogue/indoor": "faith_community",
    "chapel": "faith_community",
    "cathedral/indoor": "faith_community",
    "cathedral/outdoor": "faith_community",
    "abbey": "faith_community",

    # recovery_support
    "community_center": "recovery_support",
    "recreation_room": "recovery_support",
    "conference_room": "recovery_support",
    "meeting_room": "recovery_support",
    "classroom": "recovery_support",
    "lecture_room": "recovery_support",
    "office": "recovery_support",
    "gym/indoor": "recovery_support",

    # residential_or_transitional
    "bedroom": "residential_or_transitional",
    "living_room": "residential_or_transitional",
    "house": "residential_or_transitional",
    "apartment_building/outdoor": "residential_or_transitional",
    "kitchen": "residential_or_transitional",
    "dining_room": "residential_or_transitional",
    "bathroom": "residential_or_transitional",
    "home_office": "residential_or_transitional",
    "porch": "residential_or_transitional",
    "yard": "residential_or_transitional",
    "balcony/interior": "residential_or_transitional",
    "balcony/exterior": "residential_or_transitional",
    "garage/indoor": "residential_or_transitional",
    "residential_neighborhood": "residential_or_transitional",

    # shelter_or_dropin
    "tent/outdoor": "shelter_or_dropin",
    "dormitory": "shelter_or_dropin",
    "youth_hostel": "shelter_or_dropin",
    "motel": "shelter_or_dropin",
    "locker_room": "shelter_or_dropin",
    "campsite": "shelter_or_dropin",

    # outdoor_or_wilderness
    "park": "outdoor_or_wilderness",
    "forest_path": "outdoor_or_wilderness",
    "forest/broadleaf": "outdoor_or_wilderness",
    "forest/needleleaf": "outdoor_or_wilderness",
    "mountain": "outdoor_or_wilderness",
    "mountain_path": "outdoor_or_wilderness",
    "mountain_snowy": "outdoor_or_wilderness",
    "field/cultivated": "outdoor_or_wilderness",
    "field/wild": "outdoor_or_wilderness",
    "lake/natural": "outdoor_or_wilderness",
    "river": "outdoor_or_wilderness",
    "ocean": "outdoor_or_wilderness",
    "beach": "outdoor_or_wilderness",
    "creek": "outdoor_or_wilderness",
    "sky": "outdoor_or_wilderness",
    "valley": "outdoor_or_wilderness",
    "snowfield": "outdoor_or_wilderness",
    "glacier": "outdoor_or_wilderness",
    "trail": "outdoor_or_wilderness",
    "swamp": "outdoor_or_wilderness",
    "waterfall": "outdoor_or_wilderness",
}
