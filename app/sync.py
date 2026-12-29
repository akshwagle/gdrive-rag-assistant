"""Incremental sync: Drive listing -> diff against last sync -> download/parse/chunk/embed/index only what changed.

  new file                    -> download, parse, index
  content changed (md5/version) -> re-download, re-parse, re-index (unchanged chunk texts reuse cached embeddings)
  renamed or moved only       -> re-index stored chunks with new metadata, no download, no re-embedding
  gone from listing / trashed -> delete its chunks
  unsupported / unreadable    -> recorded with a reason, never crashes the run
"""
import dataclasses
import hashlib
import json
import logging
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from app.config import Settings
from app.connectors import make_connector
from app.connectors.base import Connector, DriveFile
from app.embedding.embedder import Embedder
from app.processing.chunker import Chunk, build_chunks
from app.processing.parsers import ParseError, parse
from app.search.store import SearchStore
from app.state import State

log = logging.getLogger(__name__)


class SyncService:
    def __init__(self, s: Settings, state: State, store: SearchStore, embedder: Embedder):
        self.s, self.state, self.store, self.embedder = s, state, store, embedder
        self.lock = threading.Lock()  # one sync at a time
        self.raw_dir = s.data_dir / "raw"
        self.raw_dir.mkdir(parents=True, exist_ok=True)

    def run(self, full: bool = False, connector: Connector | None = None, progress=lambda done, total: None) -> dict:
        if not self.lock.acquire(blocking=False):
            raise RuntimeError("a sync is already running")
        try:
            return self._run(full, connector or make_connector(self.s), progress)
        finally:
            self.lock.release()

    def _run(self, full: bool, conn: Connector, progress) -> dict:
        t0 = time.time()
        report = {k: [] for k in ("added", "updated", "renamed", "deleted", "skipped", "errors")} | {"unchanged": 0}
        remote = conn.list_files()
        known = self.state.files()
        self.store.ensure_index(self.embedder.dim)

        for i, f in enumerate(remote):
            progress(i, len(remote))
            old = known.get(f.id)
            label = f"{f.path}/{f.name}".lstrip("/")
            try:
                if old and old["version_key"] == f.version_key and old["status"] != "error" and not full:
                    if (old["name"], old["path"]) == (f.name, f.path):
                        report["unchanged"] += 1
                    else:
                        self._rename(f, old)
                        report["renamed"].append({"file": label, "from": f"{old['path']}/{old['name']}".lstrip("/")})
                elif not f.supported:
                    self._skip(f, old, f"unsupported file type ({f.mime_type})")
                    report["skipped"].append({"file": label, "reason": f"unsupported file type ({f.mime_type})"})
                else:
                    content_hash = self._ingest(conn, f)
                    # Google Docs bump `version` without edits; same text and place means nothing changed
                    if old and old["content_hash"] == content_hash and (old["name"], old["path"]) == (f.name, f.path):
                        report["unchanged"] += 1
                    else:
                        report["updated" if old else "added"].append(label)
            except ParseError as e:
                self._skip(f, old, str(e))
                report["skipped"].append({"file": label, "reason": str(e)})
            except Exception as e:  # one bad file must not stop the sync
                log.exception("failed to sync %s", label)
                self._record(f, status="error", reason=f"{type(e).__name__}: {e}")
                report["errors"].append({"file": label, "error": f"{type(e).__name__}: {e}"})

        for gone in known.keys() - {f.id for f in remote}:
            self.store.delete_doc(gone)
            self.state.delete_file(gone)
            for p in self.raw_dir.glob(f"{gone}.*"):
                p.unlink()
            report["deleted"].append(f"{known[gone]['path']}/{known[gone]['name']}".lstrip("/"))

        self.store.refresh()
        progress(len(remote), len(remote))
        report["files_seen"] = len(remote)
        report["chunks_in_index"] = self.store.count()
        report["seconds"] = round(time.time() - t0, 2)
        return report

    # ------------------------------------------------------------------ steps

    def _ingest(self, conn: Connector, f: DriveFile) -> str:
        data, mime = conn.download(f)
        ext = {"application/pdf": ".pdf", "text/plain": ".txt", "text/markdown": ".md"}.get(mime, ".docx")
        (self.raw_dir / f"{f.id}{ext}").write_bytes(data)  # keep a local copy of every synced document
        chunks, warnings = build_chunks(parse(data, mime, self.s.ocr_enabled), self.s.chunk_words, self.s.chunk_overlap_words)
        if not chunks:
            raise ParseError("no extractable text")
        content_hash = hashlib.sha256("\n".join(c.text for c in chunks).encode()).hexdigest()
        self._index(f, chunks, warnings, content_hash)
        return content_hash

    def _rename(self, f: DriveFile, old: dict) -> None:
        if old["status"] == "indexed" and old["chunks_json"]:
            chunks = [Chunk(**c) for c in json.loads(old["chunks_json"])]
            self._index(f, chunks, old["warnings"], old["content_hash"])
        else:
            self._record(f, status=old["status"], reason=old["reason"])

    def _index(self, f: DriveFile, chunks: list[Chunk], warnings: list[str], content_hash: str) -> None:
        title = Path(f.name).stem.replace("_", " ")
        vectors = self.embedder.embed_documents([c.embed_text(title) for c in chunks])
        folders = set(f.path.split("/"))
        meta = {
            "doc_id": f.id, "file_name": f.name, "path": f.path, "mime_type": f.mime_type,
            "source": "gdrive" if self.s.connector == "gdrive" else self.s.connector,
            "modified_time": f.modified_time or None, "web_link": f.web_link,
            "restricted": bool(folders & set(self.s.restricted_folders)),
            "archived": bool(folders & set(self.s.archive_folders)),
        }
        docs = [
            {**meta, "chunk_id": f"{f.id}:{i}", "section": c.section, "text": c.text, "kind": c.kind,
             "page": c.page, "embedding": v}
            for i, (c, v) in enumerate(zip(chunks, vectors))
        ]
        self.store.replace_doc(f.id, docs)
        self._record(f, status="indexed", content_hash=content_hash, chunk_count=len(chunks), warnings=warnings,
                     chunks_json=json.dumps([dataclasses.asdict(c) for c in chunks]))

    def _skip(self, f: DriveFile, old: dict | None, reason: str) -> None:
        if old and old["status"] == "indexed":
            self.store.delete_doc(f.id)  # it was searchable before; its content is no longer valid
        self._record(f, status="skipped", reason=reason)

    def _record(self, f: DriveFile, **fields) -> None:
        self.state.upsert_file({
            "id": f.id, "name": f.name, "path": f.path, "mime_type": f.mime_type, "version_key": f.version_key,
            "modified_time": f.modified_time, "web_link": f.web_link,
            "content_hash": None, "reason": None, "chunk_count": 0, "warnings": [], "chunks_json": None,
            "synced_at": datetime.now(timezone.utc).isoformat(),
            **fields,
        })
