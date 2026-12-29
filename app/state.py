"""Sync state and embedding cache in SQLite (data/state.db).

`files` remembers what each Drive file looked like at the last sync, so the next sync can tell
new / changed / renamed / deleted files apart without re-downloading everything.
"""
import json
import sqlite3
import threading
from pathlib import Path

import numpy as np

SCHEMA = """
CREATE TABLE IF NOT EXISTS files (
    id TEXT PRIMARY KEY,
    name TEXT, path TEXT, mime_type TEXT, version_key TEXT, modified_time TEXT, web_link TEXT,
    content_hash TEXT,
    status TEXT,          -- indexed | skipped | error
    reason TEXT,          -- why a file was skipped or failed
    chunk_count INTEGER DEFAULT 0,
    warnings TEXT DEFAULT '[]',
    chunks_json TEXT,     -- parsed chunks, reused when only the name or folder changes
    synced_at TEXT
);
CREATE TABLE IF NOT EXISTS embedding_cache (key TEXT PRIMARY KEY, vec BLOB);
"""


class State:
    def __init__(self, path: str | Path):
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        self.lock = threading.Lock()

    def files(self) -> dict[str, dict]:
        with self.lock:
            rows = self.db.execute("SELECT * FROM files ORDER BY path, name").fetchall()
        return {r["id"]: {**dict(r), "warnings": json.loads(r["warnings"] or "[]")} for r in rows}

    def upsert_file(self, rec: dict) -> None:
        rec = {**rec, "warnings": json.dumps(rec.get("warnings", []))}
        cols = ", ".join(rec)
        with self.lock, self.db:
            self.db.execute(
                f"INSERT OR REPLACE INTO files ({cols}) VALUES ({', '.join('?' * len(rec))})", list(rec.values())
            )

    def delete_file(self, file_id: str) -> None:
        with self.lock, self.db:
            self.db.execute("DELETE FROM files WHERE id = ?", (file_id,))

    def get_embeddings(self, keys: list[str]) -> dict[str, list[float]]:
        out = {}
        with self.lock:
            for i in range(0, len(keys), 500):
                part = keys[i:i + 500]
                q = f"SELECT key, vec FROM embedding_cache WHERE key IN ({','.join('?' * len(part))})"
                out.update({k: np.frombuffer(v, dtype=np.float32).tolist() for k, v in self.db.execute(q, part)})
        return out

    def put_embeddings(self, items: dict[str, list[float]]) -> None:
        with self.lock, self.db:
            self.db.executemany(
                "INSERT OR REPLACE INTO embedding_cache VALUES (?, ?)",
                [(k, np.asarray(v, dtype=np.float32).tobytes()) for k, v in items.items()],
            )
