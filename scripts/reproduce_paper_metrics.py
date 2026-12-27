#!/usr/bin/env python3
"""Reproduce the verified quantitative metrics reported in the DREAMS manuscript.

Computes:
1. Table 1: Geographic vs. composite proximity across Anchorage benchmark pairs
   in tests/data/locations.json (d_max = 500 km, default weights).
2. DBSCAN semantic clustering across all 23 benchmark locations
   (eps = 0.4, min_samples = 2).
3. Table 2: Temporal Narrative Graph metrics across the deterministic 30-day
   synthetic timelines from analytics_server.py (user_001, user_002, user_003)
   using PipelineConfig defaults (gap_threshold = 24 h, adjacency_threshold = 7 d).

Uses dreams_app.core.graph.graph_analysis.analyze_narrative_graph when networkx
is installed, and falls back to an exact pure-Python equivalent otherwise so the
script runs in lightweight environments.
"""

from collections import Counter, defaultdict
from datetime import datetime, timedelta
import heapq
import json
from pathlib import Path
import random
import sys
import zlib

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dreams_app.location_proximity import calculate_distance
from dreams_app.core.extra.proximity_calculator import (
    cluster_places_dbscan,
    composite_proximity,
    normalize_geographic_distance,
)
from dreams_app.core.graph.emotion_timeline import EmotionEvent, EmotionTimeline
from dreams_app.core.graph.episode_segmentation import segment_timeline_to_episodes
from dreams_app.core.graph.temporal_narrative_graph import build_narrative_graph


LOCATIONS_PATH = REPO_ROOT / "tests" / "data" / "locations.json"
BOB_SMITH_JSON_PATH = REPO_ROOT / "sample-data" / "bob-smith" / "bob-smith.json"

TABLE_1_PAIRS = [
    ("church_001", "church_002"),
    ("hospital_001", "hospital_002"),
    ("church_001", "hospital_001"),
]

SAMPLE_USERS = [
    ("user_001", "Alice"),
    ("user_002", "Bob"),
    ("user_003", "Carol"),
]

GAP_THRESHOLD = timedelta(hours=24)
ADJACENCY_THRESHOLD = timedelta(days=7)


def generate_sample_posts(user_id: str) -> list:
    """Mirror analytics_server.generate_sample_posts without importing Flask."""
    rng = random.Random(zlib.crc32(user_id.encode("utf-8")))
    base_time = datetime(2024, 1, 1, 9, 0, 0)
    emotions = ["positive", "neutral", "negative"]

    num_posts = rng.randint(20, 40)
    if "001" in user_id:
        weights = [0.6, 0.3, 0.1]
    elif "002" in user_id:
        weights = [0.2, 0.5, 0.3]
    else:
        weights = [0.3, 0.3, 0.4]

    posts = []
    for i in range(num_posts):
        day_offset = rng.randint(0, 29)
        hour_offset = rng.randint(0, 23)
        minute_offset = rng.randint(0, 59)
        timestamp = base_time + timedelta(
            days=day_offset, hours=hour_offset, minutes=minute_offset
        )
        emotion = rng.choices(emotions, weights=weights)[0]
        posts.append(
            {
                "_id": f"post_{user_id}_{i}",
                "user_id": user_id,
                "timestamp": timestamp,
                "sentiment": {"label": emotion, "score": rng.uniform(0.5, 1.0)},
            }
        )

    posts.sort(key=lambda p: p["timestamp"])

    if user_id == "user_002" and BOB_SMITH_JSON_PATH.exists():
        bob_data = json.loads(BOB_SMITH_JSON_PATH.read_text(encoding="utf-8"))
        photos = bob_data.get("photos", [])
        earliest = posts[0]["timestamp"] if posts else base_time
        for i, photo in enumerate(photos):
            img_time = earliest - timedelta(days=len(photos) - i)
            category = photo.get("category", "neutral")
            sentiment_label = {"happy": "positive", "sad": "negative"}.get(
                category, "neutral"
            )
            posts.insert(
                0,
                {
                    "_id": f"post_{user_id}_img_{i}",
                    "user_id": user_id,
                    "timestamp": img_time,
                    "sentiment": {"label": sentiment_label, "score": 0.9},
                },
            )
        posts.sort(key=lambda p: p["timestamp"])

    return posts


def _analyze_graph_fallback(graph) -> dict:
    """Exact pure-Python equivalent of graph_analysis.analyze_narrative_graph."""
    n = graph.node_count()
    e = graph.edge_count()
    density = (2.0 * e) / (n * (n - 1)) if n > 1 else 0.0

    adj = {i: [] for i in range(n)}
    for edge in graph.edges:
        dist = max(1.0 - edge.weight, 1e-9)
        adj[edge.source_index].append((edge.target_index, edge.weight, dist))

    # Weakly connected components
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for edge in graph.edges:
        ra, rb = find(edge.source_index), find(edge.target_index)
        if ra != rb:
            parent[ra] = rb
    wcc = len({find(i) for i in range(n)}) if n > 0 else 0

    # Brandes weighted betweenness centrality over inverted distances
    cb = {i: 0.0 for i in range(n)}
    for s in range(n):
        stack = []
        preds = {w: [] for w in range(n)}
        sigma = {w: 0.0 for w in range(n)}
        sigma[s] = 1.0
        dists = {}
        seen = {s: 0.0}
        pq = [(0.0, s)]
        while pq:
            dist_v, v = heapq.heappop(pq)
            if v in dists:
                continue
            dists[v] = dist_v
            stack.append(v)
            for w, _, d_vw in adj[v]:
                vw_dist = dist_v + d_vw
                if w not in dists and (w not in seen or vw_dist < seen[w] - 1e-12):
                    seen[w] = vw_dist
                    heapq.heappush(pq, (vw_dist, w))
                    sigma[w] = sigma[v]
                    preds[w] = [v]
                elif w in seen and abs(vw_dist - seen[w]) <= 1e-12:
                    sigma[w] += sigma[v]
                    preds[w].append(v)
        delta = {w: 0.0 for w in range(n)}
        while stack:
            w = stack.pop()
            for v in preds[w]:
                delta[v] += (sigma[v] / sigma[w]) * (1.0 + delta[w])
            if w != s:
                cb[w] += delta[w]
    scale = 1.0 / ((n - 1) * (n - 2)) if n > 2 else 1.0
    for k in cb:
        cb[k] *= scale

    # Weighted PageRank (alpha = 0.85, uniform dangling redistribution)
    alpha = 0.85
    pr = {i: 1.0 / n for i in range(n)} if n > 0 else {}
    out_w = {i: sum(w for _, w, _ in adj[i]) for i in range(n)}
    for _ in range(300):
        dangling = sum(pr[i] for i in range(n) if out_w[i] == 0)
        new_pr = {i: (1.0 - alpha) / n + alpha * dangling / n for i in range(n)}
        for u in range(n):
            if out_w[u] > 0:
                for v, w, _ in adj[u]:
                    new_pr[v] += alpha * pr[u] * (w / out_w[u])
        if sum(abs(new_pr[i] - pr[i]) for i in range(n)) < 1e-11:
            pr = new_pr
            break
        pr = new_pr

    # Dominant label per episode & simple cycles on label-level graph
    dom = [
        Counter(ev.emotion_label for ev in ep.events).most_common(1)[0][0]
        if ep.events
        else None
        for ep in graph.nodes
    ]
    label_adj = defaultdict(set)
    for edge in graph.edges:
        u_lbl, v_lbl = dom[edge.source_index], dom[edge.target_index]
        if u_lbl is not None and v_lbl is not None:
            label_adj[u_lbl].add(v_lbl)

    cycles = []
    nodes = sorted(label_adj.keys())
    for start in nodes:
        def dfs(curr, path, visited):
            for nxt in sorted(label_adj.get(curr, ())):
                if nxt == start:
                    cycles.append(list(path))
                elif nxt > start and nxt not in visited:
                    dfs(nxt, path + [nxt], visited | {nxt})
        dfs(start, [start], {start})
    cycles.sort(key=len)

    return {
        "graph_summary": {
            "node_count": n,
            "edge_count": e,
            "density": density,
            "connected_components": wcc,
            "is_dag": all(edge.source_index < edge.target_index for edge in graph.edges),
        },
        "node_metrics": [
            {
                "node_index": i,
                "betweenness_centrality": cb[i],
                "pagerank": pr[i],
            }
            for i in range(n)
        ],
        "pattern_analysis": {
            "emotional_cycles": cycles,
        },
    }


def analyze_graph(graph) -> tuple[dict, str]:
    try:
        from dreams_app.core.graph.graph_analysis import analyze_narrative_graph
        return analyze_narrative_graph(graph), "graph_analysis.analyze_narrative_graph (networkx)"
    except ImportError:
        return _analyze_graph_fallback(graph), "pure-Python fallback (networkx not installed)"


def reproduce_table_1_and_dbscan() -> None:
    data = json.loads(LOCATIONS_PATH.read_text(encoding="utf-8"))
    locations = data["locations"]
    by_id = {loc["id"]: loc for loc in locations}

    print("=== TABLE 1: Proximity Score Comparison (d_max = 500 km, default weights) ===")
    print(f"{'Location A':<34} {'Location B':<34} {'Dist(km)':>8} {'Geo':>7} {'Comp':>7} {'DiffLang':>8}")
    for a_id, b_id in TABLE_1_PAIRS:
        loc_a = by_id[a_id]
        loc_b = by_id[b_id]
        dist_km = calculate_distance(
            loc_a["coordinates"]["lat"],
            loc_a["coordinates"]["lon"],
            loc_b["coordinates"]["lat"],
            loc_b["coordinates"]["lon"],
        ) / 1000.0
        geo_prox = normalize_geographic_distance(dist_km, max_distance_km=500.0)
        comp = composite_proximity(
            {**loc_a, "geo_proximity": geo_prox},
            {**loc_b, "geo_proximity": geo_prox},
        )
        diff_lang = composite_proximity(
            {**loc_a, "geo_proximity": geo_prox, "language": "english"},
            {**loc_b, "geo_proximity": geo_prox, "language": "spanish"},
        )
        print(
            f"{loc_a['name']:<34} {loc_b['name']:<34} {dist_km:>8.2f} "
            f"{geo_prox:>7.3f} {comp:>7.3f} {diff_lang:>8.3f}"
        )

    print("\n=== DBSCAN Clustering (all 23 benchmark locations, eps = 0.4, min_samples = 2) ===")
    labels = cluster_places_dbscan(locations, eps=0.4, min_samples=2)
    clusters = defaultdict(list)
    for loc, label in zip(locations, labels):
        clusters[label].append(loc["id"])
    cluster_ids = sorted(k for k in clusters if k >= 0)
    print(f"Clusters formed: {len(cluster_ids)} | Noise points: {len(clusters.get(-1, []))}")
    for cid in cluster_ids:
        print(f"  cluster_{cid}: {clusters[cid]}")
    print(f"  noise (-1): {clusters.get(-1, [])}")


def reproduce_table_2() -> None:
    print("\n=== TABLE 2: Temporal Narrative Graph Metrics (gap = 24 h, adj = 7 d) ===")
    print(f"{'Profile':<18} {'Events':>6} {'Nodes':>6} {'Edges':>6} {'Density':>8} {'MaxBetw':>8} {'MaxPR':>8} {'DAG':>5} {'WCC':>4}")
    backend_note = None
    for user_id, display_name in SAMPLE_USERS:
        posts = generate_sample_posts(user_id)
        events = tuple(
            EmotionEvent(
                timestamp=p["timestamp"],
                emotion_label=p["sentiment"]["label"],
                score=p["sentiment"]["score"],
                source_id=p["_id"],
            )
            for p in posts
        )
        timeline = EmotionTimeline(subject_id=user_id, events=events)
        episodes = segment_timeline_to_episodes(timeline, GAP_THRESHOLD)
        graph = build_narrative_graph(episodes, adjacency_threshold=ADJACENCY_THRESHOLD)
        metrics, backend_note = analyze_graph(graph)
        summary = metrics["graph_summary"]
        max_betw = max(
            (m["betweenness_centrality"] for m in metrics["node_metrics"]), default=0.0
        )
        max_pr = max((m["pagerank"] for m in metrics["node_metrics"]), default=0.0)
        cycles = metrics["pattern_analysis"]["emotional_cycles"]
        profile_label = f"{user_id} ({display_name})"
        print(
            f"{profile_label:<18} {len(posts):>6} {summary['node_count']:>6} "
            f"{summary['edge_count']:>6} {summary['density']:>8.4f} {max_betw:>8.4f} "
            f"{max_pr:>8.4f} {str(summary['is_dag']):>5} {summary['connected_components']:>4}"
        )
        print(f"  label cycles: {cycles}")
    if backend_note:
        print(f"Analyzer backend: {backend_note}")


def main() -> None:
    reproduce_table_1_and_dbscan()
    reproduce_table_2()


if __name__ == "__main__":
    main()
