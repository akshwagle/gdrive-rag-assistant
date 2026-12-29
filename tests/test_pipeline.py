"""Sync and answer logic with in-memory fakes for OpenSearch, the embedding model and the LLM."""
import shutil
from dataclasses import replace

import pytest

from app.config import Settings
from app.connectors.local import LocalConnector
from app.rag.answer import NOT_FOUND, Answerer, build_filters
from app.state import State
from app.sync import SyncService


class FakeStore:
    def __init__(self):
        self.docs: dict[str, dict] = {}

    def ensure_index(self, dim): ...
    def refresh(self): ...
    def count(self): return len(self.docs)

    def replace_doc(self, doc_id, docs):
        self.delete_doc(doc_id)
        self.docs.update({d["chunk_id"]: d for d in docs})

    def delete_doc(self, doc_id):
        self.docs = {k: d for k, d in self.docs.items() if d["doc_id"] != doc_id}

    def search(self, query, vector, k, filters):
        words = set(query.lower().split())
        hits = [d for d in self.docs.values() if not d["restricted"] and not d["archived"]]
        return sorted(hits, key=lambda d: -len(words & set(d["text"].lower().split())))[:k]


class FakeEmbedder:
    dim = 3

    def __init__(self):
        self.embedded = 0

    def embed_documents(self, texts):
        self.embedded += len(texts)
        return [[1.0, 0.0, 0.0] for _ in texts]

    def embed_query(self, q):
        return [1.0, 0.0, 0.0]


class FakeLLM:
    def __init__(self, reply):
        self.reply, self.calls = reply, 0

    def complete(self, system, user):
        self.calls += 1
        return self.reply


@pytest.fixture
def env(tmp_path):
    drive = tmp_path / "drive"
    for folder, name, text in [
        ("Policies", "Refund.txt", "Customers may request a refund within 14 days of delivery."),
        ("SOPs", "IT_Security_SOP.txt", "Report a lost laptop to the IT helpdesk within 2 hours."),
        ("Restricted", "Pay.txt", "CEO salary is 100."),
        ("Archive", "Refund_old.txt", "Customers may request a refund within 30 days of delivery."),
    ]:
        (drive / folder).mkdir(parents=True, exist_ok=True)
        (drive / folder / name).write_text(text)
    (drive / "Policies" / "photo.png").write_bytes(b"\x89PNG")
    (drive / "Policies" / "empty.txt").write_text("")
    s = Settings(connector="local", local_drive_dir=str(drive), data_dir=tmp_path / "data", _env_file=None)
    s.data_dir.mkdir()
    store, emb = FakeStore(), FakeEmbedder()
    svc = SyncService(s, State(s.data_dir / "state.db"), store, emb)
    return s, drive, svc, store, emb


def sync(svc, drive):
    return svc.run(connector=LocalConnector(drive))


def test_first_sync_indexes_supported_files_and_explains_skips(env):
    _, drive, svc, store, _ = env
    r = sync(svc, drive)
    assert sorted(r["added"]) == ["Archive/Refund_old.txt", "Policies/Refund.txt", "Restricted/Pay.txt", "SOPs/IT_Security_SOP.txt"]
    assert {x["file"]: x["reason"] for x in r["skipped"]} == {
        "Policies/empty.txt": "empty file", "Policies/photo.png": "unsupported file type (image/png)"}
    flags = {d["file_name"]: (d["restricted"], d["archived"], d["source"]) for d in store.docs.values()}
    assert flags["Pay.txt"][0] and flags["Refund_old.txt"][1] and flags["Refund.txt"] == (False, False, "local")


def test_resync_is_incremental(env):
    _, drive, svc, store, emb = env
    sync(svc, drive)
    before = emb.embedded
    r = sync(svc, drive)
    assert r["unchanged"] == 6 and not (r["added"] or r["updated"] or r["skipped"]) and emb.embedded == before

    # edit in place (same file id), rename, delete
    (drive / "Policies" / "Refund.txt").write_text("Customers may request a refund within 10 days of delivery.")
    shutil.move(drive / "SOPs" / "IT_Security_SOP.txt", drive / "SOPs" / "SOP-SEC-014.txt")
    (drive / "Archive" / "Refund_old.txt").unlink()
    r = sync(svc, drive)
    assert r["updated"] == ["Policies/Refund.txt"]
    assert r["renamed"] == [{"file": "SOPs/SOP-SEC-014.txt", "from": "SOPs/IT_Security_SOP.txt"}]
    assert r["deleted"] == ["Archive/Refund_old.txt"]
    names = {d["file_name"]: d["text"] for d in store.docs.values()}
    assert "10 days" in names["Refund.txt"] and "SOP-SEC-014.txt" in names and "Refund_old.txt" not in names


def test_new_version_with_same_text_counts_as_unchanged(env):
    _, drive, svc, _, _ = env
    sync(svc, drive)

    class Bumped(LocalConnector):  # like a Google Doc whose `version` moved without an edit
        def list_files(self):
            return [replace(f, version_key=f.version_key + "-v2") for f in super().list_files()]

    r = svc.run(connector=Bumped(drive))
    assert not r["updated"] and r["unchanged"] == 4  # the 4 indexed files; the 2 skipped files re-skip


def test_answer_maps_citations_to_sources_and_caches(env):
    s, drive, svc, store, emb = env
    sync(svc, drive)
    llm = FakeLLM("Refunds within 14 days [1].")
    a = Answerer(s, store, emb, llm)
    out = a.ask("refund within days")
    assert out["sources"] == ["Refund.txt"] and out["citations"][0]["path"] == "Policies" and not out["cached"]
    assert a.ask("Refund  within days")["cached"] and llm.calls == 1  # normalised query hits the cache
    a.invalidate()
    assert not a.ask("refund within days")["cached"]


def test_not_found_returns_no_sources(env):
    s, drive, svc, store, emb = env
    sync(svc, drive)
    out = Answerer(s, store, emb, FakeLLM(NOT_FOUND)).ask("stock options")
    assert out == {"answer": NOT_FOUND, "sources": [], "citations": [], "cached": False}


def test_filters_hide_restricted_and_archive_by_default():
    s = Settings(_env_file=None)
    assert build_filters({}, False, s) == [{"term": {"restricted": False}}, {"term": {"archived": False}}]
    f = build_filters({"include_archived": True, "folders": ["HR"], "modified_after": "2026-01-01"}, True, s)
    assert {"term": {"archived": False}} not in f and {"term": {"restricted": False}} not in f
    assert {"range": {"modified_time": {"gte": "2026-01-01"}}} in f
