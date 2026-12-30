from contextlib import closing
from datetime import datetime
import logging
import os
import sqlite3
import threading

logger = logging.getLogger(__name__)


class SQLiteManager:
    """Manages the structured metadata mapping to SQL arrays."""

    def __init__(self, db_path: str = "./data/dreams.sqlite"):
        self.db_path = db_path
        self._initialized = False
        self._lock = threading.Lock()

    def _ensure_initialized(self) -> bool:
        if self._initialized:
            return True
        with self._lock:
            if self._initialized:
                return True
            if self._init_db():
                self._initialized = True
                return True
            return False

    def _init_db(self) -> bool:
        try:
            parent_dir = os.path.dirname(self.db_path)
            if parent_dir:
                os.makedirs(parent_dir, exist_ok=True)
            with closing(sqlite3.connect(self.db_path)) as conn:
                with conn:
                    conn.execute("""
                        CREATE TABLE IF NOT EXISTS posts (
                            id INTEGER PRIMARY KEY AUTOINCREMENT,
                            user_id TEXT,
                            image_path TEXT,
                            caption TEXT,
                            timestamp TEXT,
                            sentiment_label TEXT,
                            sentiment_score REAL
                        )
                    """)
            logger.info(f"Initialized SQLite database at {self.db_path}")
            return True
        except Exception as e:
            logger.error(f"Failed to initialize SQLite DB: {e}")
            return False

    def insert_post(
        self,
        user_id: str,
        image_path: str,
        caption: str,
        timestamp: datetime,
        sentiment_label: str,
        sentiment_score: float,
    ) -> int:
        if not self._ensure_initialized():
            return -1
        try:
            with closing(sqlite3.connect(self.db_path)) as conn:
                with conn:
                    cursor = conn.execute(
                        """
                        INSERT INTO posts (user_id, image_path, caption, timestamp, sentiment_label, sentiment_score)
                        VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        (
                            user_id,
                            image_path,
                            caption,
                            timestamp.isoformat(),
                            sentiment_label,
                            sentiment_score,
                        ),
                    )
                    return cursor.lastrowid
        except Exception as e:
            logger.error(f"Failed to insert post: {e}")
            return -1


# Singleton instance
db_manager = SQLiteManager()
