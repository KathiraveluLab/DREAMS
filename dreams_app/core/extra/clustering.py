import logging
import numpy as np

try:
    import hdbscan
except ImportError:  # pragma: no cover - optional in lightweight test envs
    hdbscan = None

logger = logging.getLogger(__name__)

def _embed_keywords(keywords):
    """Embed keyword text with the model used for keyword extraction.

    Returns None when the model is not available.
    """
    from dreams_app.core.extra.keywords import _get_keyword_model

    model = _get_keyword_model()
    if model is None:
        return None
    return model.encode(keywords)


def _normalize_vector(vec):
    """Return a finite 1D float ndarray for a valid embedding, or None."""
    if vec is None or isinstance(vec, (str, bytes, dict)):
        return None
    try:
        arr = np.asarray(vec, dtype=float)
    except (TypeError, ValueError):
        return None
    if arr.ndim != 1 or arr.size == 0 or not np.all(np.isfinite(arr)):
        return None
    return arr


def get_vectors_and_metadata(doc, embed=None):
    """Collect one vector per keyword of a user's document.

    upload_post stores keywords without their embedding, so keywords that have no
    stored embedding are embedded on demand with ``embed`` (a function taking a list
    of keyword strings and returning one vector each). Without ``embed`` they are
    left out.
    """
    if not isinstance(doc, dict):
        return np.array([]), []

    vectors = []
    metadata = []
    to_embed = []

    for sentiment in ['positive_keywords', 'negative_keywords']:
        items = doc.get(sentiment)
        if not isinstance(items, list):
            continue
        for kw in items:
            if not isinstance(kw, dict):
                continue
            keyword = kw.get('keyword')
            entry = {
                'keyword': keyword,
                'sentiment': sentiment
            }
            vec = _normalize_vector(kw.get('embedding'))
            if vec is not None:
                vectors.append(vec)
                metadata.append(entry)
            elif embed is not None and isinstance(keyword, str) and keyword.strip():
                to_embed.append(entry)

    if to_embed:
        embedded = embed([entry['keyword'] for entry in to_embed])
        if embedded is not None:
            if len(embedded) != len(to_embed):
                raise ValueError(
                    f"Expected {len(to_embed)} embeddings, got {len(embedded)}"
                )
            for raw_vec, entry in zip(embedded, to_embed):
                vec = _normalize_vector(raw_vec)
                if vec is not None:
                    vectors.append(vec)
                    metadata.append(entry)

    if not vectors:
        return np.array([]), []

    return np.array(vectors), metadata

def cluster_keywords_for_all_users(keywords_collection):
    if hdbscan is None:
        logger.warning("hdbscan is not installed; skipping keyword clustering")
        return

    all_users = keywords_collection.find({})

    for doc in all_users:
        if not isinstance(doc, dict):
            continue
        user_id = doc.get('user_id')
        if not user_id:
            continue

        try:
            vectors, metadata = get_vectors_and_metadata(doc, embed=_embed_keywords)
            if len(vectors) < 2:
                logger.debug(f"Skipping user {user_id}: insufficient data ({len(vectors)} vectors)")
                continue  # Skip clustering if insufficient data

            logger.debug(f"Clustering user {user_id}: vectors shape {vectors.shape}")
            logger.debug(f"Sample vectors for user {user_id} (first 5): {vectors[:5]}")

            clusterer = hdbscan.HDBSCAN(min_cluster_size=2, metric='euclidean')
            cluster_labels = clusterer.fit_predict(vectors)

            unique_clusters = len(set(cluster_labels)) - (1 if -1 in cluster_labels else 0)
            noise_count = np.sum(cluster_labels == -1)
            logger.info(f"HDBSCAN produced {unique_clusters} clusters for user {user_id} ({noise_count} noise points)")

            clustered_result = []
            for i, label in enumerate(cluster_labels):
                clustered_result.append({
                    'keyword': metadata[i]['keyword'],
                    'sentiment': metadata[i]['sentiment'],
                    'cluster': int(label) if label != -1 else 'noise'
                })

            # Store result back in document
            keywords_collection.update_one(
                {'user_id': user_id},
                {'$set': {'clustered_keywords': clustered_result}}
            )
        except Exception:
            logger.exception("Clustering failed for user_id=%s; skipping this user", user_id)
            continue

    logger.info("Clustering complete for all users")
