"""Vector store utilities for managing Multiplex Graph embeddings."""

import logging
import os
import threading
from typing import Any, Dict, List

try:
    import chromadb
except ImportError:
    logging.warning("chromadb not installed. Vector storage will be disabled.")
    chromadb = None

logger = logging.getLogger(__name__)


class VectorStore:
    """Manages persistent ChromaDB collections for Multiplex Graph layers."""

    def __init__(self, persist_dir: str = "./data/chroma_db"):
        self.persist_dir = persist_dir
        self._client = None
        self._collections: Dict[str, Any] = {}
        self._initialized = False
        self._lock = threading.Lock()

    def _ensure_initialized(self) -> None:
        if self._initialized:
            return
        with self._lock:
            if self._initialized:
                return
            if chromadb is None:
                self._initialized = True
                return
            try:
                os.makedirs(self.persist_dir, exist_ok=True)
                self._client = chromadb.PersistentClient(path=self.persist_dir)
                self._collections = {
                    "text_embeddings": self._client.get_or_create_collection(
                        name="pipeline_text_embeddings",
                        metadata={"description": "Text caption embeddings"},
                    ),
                    "image_embeddings": self._client.get_or_create_collection(
                        name="pipeline_image_embeddings",
                        metadata={"description": "CLIP vision embeddings"},
                    ),
                    "layer_2_semantic": self._client.get_or_create_collection(
                        name="pipeline_layer_2_semantic",
                        metadata={"description": "Location semantic embeddings"},
                    ),
                }
                # Set last, so a failed attempt is retried and other threads wait
                self._initialized = True
                logger.info(
                    f"Initialized ChromaDB at {self.persist_dir} with {len(self._collections)} collections"
                )
            except Exception as e:
                logger.error(f"Failed to initialize ChromaDB: {e}")
                self._client = None
                self._collections = {}

    @property
    def client(self):
        self._ensure_initialized()
        return self._client

    @property
    def collections(self) -> Dict[str, Any]:
        self._ensure_initialized()
        return self._collections

    def store_vector(
        self,
        collection_name: str,
        doc_id: str,
        embedding: List[float],
        metadata: Dict[str, Any] = None,
    ):
        """Store a single embedding vector in the specified collection."""
        self._ensure_initialized()
        if not self._client:
            return False

        if collection_name not in self._collections:
            logger.warning(
                "Unknown vector collection '%s'; vector for %s was not stored",
                collection_name,
                doc_id,
            )
            return False

        try:
            self._collections[collection_name].upsert(
                ids=[doc_id],
                embeddings=[embedding],
                metadatas=[metadata or {}],
            )
            return True
        except Exception as e:
            logger.error(f"Failed to store vector in {collection_name}: {e}")
            return False


# Singleton instance
vector_store = VectorStore()
