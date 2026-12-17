"""Process-safe answer cache (sqlite, WAL) keyed by a discretised state summary.

LLM calls are slow and billed against the subscription. Many stages present the
same discretised situation (same state, dominant attacker strategy, rounded
mixtures, active set, ...), so the answer is reused. Disable with llm.cache=false
for full fidelity; the hit rate is reported in the results.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
import time
from typing import Any

_LOCK = threading.Lock()


class AnswerCache:
    def __init__(self, path: str | None, enabled: bool = True):
        self.enabled = bool(enabled and path)
        self.path = path
        self._conn: sqlite3.Connection | None = None
        if self.enabled:
            os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)

    def _db(self) -> sqlite3.Connection:
        if self._conn is None:
            self._conn = sqlite3.connect(self.path, timeout=60, check_same_thread=False)
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("CREATE TABLE IF NOT EXISTS answers (key TEXT PRIMARY KEY, value TEXT, created REAL)")
            self._conn.commit()
        return self._conn

    @staticmethod
    def make_key(*parts: Any) -> str:
        blob = json.dumps(parts, sort_keys=True, default=str, separators=(",", ":"))
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def get(self, key: str) -> dict[str, Any] | None:
        if not self.enabled:
            return None
        with _LOCK:
            for attempt in range(5):
                try:
                    row = self._db().execute("SELECT value FROM answers WHERE key=?", (key,)).fetchone()
                    return json.loads(row[0]) if row else None
                except sqlite3.OperationalError:
                    time.sleep(0.2 * (attempt + 1))
        return None

    def put(self, key: str, value: dict[str, Any]) -> None:
        if not self.enabled:
            return
        with _LOCK:
            for attempt in range(5):
                try:
                    self._db().execute("INSERT OR REPLACE INTO answers VALUES (?,?,?)", (key, json.dumps(value), time.time()))
                    self._db().commit()
                    return
                except sqlite3.OperationalError:
                    time.sleep(0.2 * (attempt + 1))

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None
