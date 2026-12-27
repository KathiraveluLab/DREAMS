# Location-Proximity Analysis Extension

## Overview

The location-proximity modules in DREAMS analyze **multi-dimensional location proximity** to understand how semantically similar places relate to emotional patterns in recovery journeys.

**Key Innovation**: Goes beyond GPS coordinates to consider categorical, linguistic, cultural, and CHIME place-emotion dimensions of location similarity.

---

## Implemented Module Locations

```text
DREAMS/
├── dreams_app/
│   ├── location_proximity.py                     # Haversine distance & BFS coordinate clustering
│   ├── core/extra/
│   │   ├── location_extractor.py                 # EXIF GPS + OSM Nominatim + MiniLM embedding
│   │   ├── proximity_calculator.py               # Multi-dimensional proximity & DBSCAN clustering
│   │   ├── place_emotion_signature.py            # CHIME Place-Emotion Signatures & recovery anchors
│   │   ├── proximity_trajectory.py               # OLS place-type trend slopes
│   │   └── location_analysis.py                  # Privacy-conscious place-type trend summaries
│   └── core/graph/
│       └── place_narrative_bridge.py             # Edge-weight blending with CHIME place proximity
├── scripts/
│   └── reproduce_paper_metrics.py                # Reproduces Table 1, DBSCAN, and Table 2 metrics
└── tests/
    ├── data/
    │   ├── locations.json                        # 23 Anchorage benchmark locations
    │   ├── sentiments.json                       # Sample location-sentiment records
    │   └── expected_results.json                 # Reference expectations
    ├── test_location_proximity.py
    ├── test_proximity_calculator.py
    ├── test_place_emotion_signature.py
    ├── test_proximity_trajectory.py
    ├── test_location_enrichment.py
    └── test_location_analysis.py
```

---

## Reproducing Paper Metrics

Run from the repository root:

```bash
python scripts/reproduce_paper_metrics.py
```

**Verified Output (Table 1, `d_max = 500 km`, default weights `alpha=0.3, beta=0.4, gamma=0.15, delta=0.15`)**:

```text
St. Mary's Catholic Church         vs. Holy Trinity Orthodox Cathedral  : geo=0.998, comp=0.879 (0.38 km)
Alaska Native Medical Center       vs. Providence Alaska Medical Center : geo=0.984, comp=0.875 (2.61 km)
St. Mary's Catholic Church         vs. Alaska Native Medical Center     : geo=0.980, comp=0.444 (3.38 km; 0.294 if linguistic tags differ)
```

Across all 23 benchmark locations in `tests/data/locations.json`, `cluster_places_dbscan(eps=0.4, min_samples=2)` partitions the 18 multi-instance sites into **7 semantic clusters** (parks, hospitals, churches, restaurants, schools, museums, cafes) and marks the **5 singleton place types** (library, theater, gym, pharmacy, bank) as noise (`-1`).

---

## Key Features

### 1. Multi-Dimensional Proximity (`proximity_calculator.py`)
Calculates location similarity using:
- **Geographic**: Physical distance via Haversine exponential decay (`d_max = 500 km`)
- **Categorical**: Place type relationships (`1.0` identical, `0.5` related such as hospital/clinic, `0.0` unrelated)
- **Linguistic**: Exact normalized language match (`1.0` match, `0.0` otherwise)
- **Cultural**: Jaccard similarity over cultural attribute tags
- **Dynamic renormalization**: Missing dimensions are excluded and weights are renormalized over known dimensions.

### 2. Place-Emotion Signatures & Recovery Anchors (`place_emotion_signature.py`)
- Aggregates per-visit 5-dimensional CHIME vectors and RMS volatility
- Computes cosine affective similarity between place categories (`chime_proximity`)
- Ranks stable recovery anchor environments across target dimensions (default: `Hope`, `Connectedness`; `min_visits = 2`, `threshold = 0.6`)

### 3. Semantic Clustering & Longitudinal Trajectories
- Coordinate-based BFS connected-component clustering (`dreams_app/location_proximity.py`)
- Precomputed-distance DBSCAN clustering (`cluster_places_dbscan`) without requiring a predefined cluster count
- OLS linear trend slopes across ordered distinct visit timestamps (`proximity_trajectory.py`, `TREND_THRESHOLD = 0.01`)
- Composable place-emotion edge-weight blending for Temporal Narrative Graphs (`place_narrative_bridge.py`, default `place_weight = 0.3`)

---

## Example Usage

### Composite Proximity & DBSCAN Clustering
```python
from dreams_app.core.extra.proximity_calculator import (
    composite_proximity,
    cluster_places_dbscan,
)

score = composite_proximity(place_a, place_b)
labels = cluster_places_dbscan(places, eps=0.4, min_samples=2)
```

### CHIME Place-Emotion Signatures & Anchors
```python
from dreams_app.core.extra.place_emotion_signature import (
    build_place_signature,
    chime_proximity,
    detect_recovery_anchors,
)

park_sig = build_place_signature("park", park_chime_scores)
anchors = detect_recovery_anchors({"park": park_sig}, min_visits=2, threshold=0.6)
```

### Place-Narrative Graph Bridge
```python
from dreams_app.core.graph.place_narrative_bridge import (
    enrich_narrative_edges_with_place_proximity,
)

bridged_graph = enrich_narrative_edges_with_place_proximity(
    graph, episode_place_signatures, place_weight=0.3
)
```

---

## Integration with DREAMS

### Asynchronous Upload Enrichment (`dreams_app/app/ingestion/routes.py`)
```python
from dreams_app.core.extra.location_extractor import (
    extract_gps_from_image,
    enrich_location,
)

gps_data = extract_gps_from_image(image_path)
# Enriched asynchronously via OSM Nominatim (1.1 s lock, 10,000-entry LRU cache)
# and encoded with all-MiniLM-L6-v2 into ChromaDB layer_2_semantic.
```

### Dashboard Route (`dreams_app/app/dashboard/main.py`)
- Route: `GET /user/<target>/location_analysis`
- Uses `dreams_app.core.extra.location_analysis.build_location_trend_summaries` to render aggregated, coordinate-free place-type CHIME summaries and trends.

---

## Testing

```bash
pytest tests/test_location_proximity.py tests/test_proximity_calculator.py tests/test_place_emotion_signature.py tests/test_proximity_trajectory.py tests/test_location_enrichment.py tests/test_location_analysis.py -v
```

---

## Research Documentation

- [location_proximity/README.md](location_proximity/README.md)
- [location_proximity/RESEARCH.md](location_proximity/RESEARCH.md)

---

**Project**: https://github.com/KathiraveluLab/DREAMS  
**Mentors**: Jihye Kwon, Pradeeban Kathiravelu
