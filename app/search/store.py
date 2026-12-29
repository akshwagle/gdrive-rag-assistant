"""OpenSearch index: chunk text + embedding + metadata, searched with hybrid BM25 + k-NN.

Why hybrid: dense vectors find paraphrases ("lose my laptop" -> "lost or stolen laptop"), BM25 finds
rare exact terms that embeddings blur ("SOP-SEC-014", "G7", "Kaveri", "learning budget" buried in a
section about remote work). The two ranked lists are fused with reciprocal rank fusion (RRF).
"""
from opensearchpy import OpenSearch, helpers

from app.config import Settings

RRF_K = 60


class SearchStore:
    def __init__(self, s: Settings):
        self.s = s
        self.index = s.index_name
        self.client = OpenSearch(s.opensearch_url, timeout=30)

    def ensure_index(self, dim: int) -> None:
        if self.client.indices.exists(index=self.index):
            return
        self.client.indices.create(index=self.index, body={
            "settings": {"index": {"knn": True, "number_of_shards": 1, "number_of_replicas": 0}},
            "mappings": {"properties": {
                "chunk_id": {"type": "keyword"},
                "doc_id": {"type": "keyword"},
                "file_name": {"type": "text", "fields": {"raw": {"type": "keyword"}}},
                "path": {"type": "keyword"},
                "mime_type": {"type": "keyword"},
                "source": {"type": "keyword"},
                "section": {"type": "text", "analyzer": "english"},
                "text": {"type": "text", "analyzer": "english"},
                "kind": {"type": "keyword"},
                "page": {"type": "integer"},
                "modified_time": {"type": "date"},
                "web_link": {"type": "keyword", "index": False},
                "restricted": {"type": "boolean"},
                "archived": {"type": "boolean"},
                "embedding": {"type": "knn_vector", "dimension": dim, "method": {
                    "name": "hnsw", "engine": "lucene", "space_type": "cosinesimil",
                    "parameters": {"m": 16, "ef_construction": 128},
                }},
            }},
        })

    def replace_doc(self, doc_id: str, docs: list[dict]) -> None:
        self.delete_doc(doc_id)
        if docs:
            helpers.bulk(self.client, ({"_index": self.index, "_id": d["chunk_id"], "_source": d} for d in docs))

    def delete_doc(self, doc_id: str) -> None:
        self.client.delete_by_query(index=self.index, body={"query": {"term": {"doc_id": doc_id}}},
                                    conflicts="proceed", refresh=True)

    def refresh(self) -> None:
        self.client.indices.refresh(index=self.index)

    def count(self) -> int:
        if not self.client.indices.exists(index=self.index):
            return 0
        return self.client.count(index=self.index)["count"]

    def search(self, query: str, vector: list[float], k: int, filters: list[dict]) -> list[dict]:
        """Return up to k chunks (with `score`), best first. `filters` are OpenSearch filter clauses."""
        n = max(k * 4, 20)
        flt = {"bool": {"filter": filters}}
        src = {"excludes": ["embedding"]}
        bm25 = self.client.search(index=self.index, body={
            "size": n, "_source": src,
            "query": {"bool": {"filter": filters, "must": {"multi_match": {
                "query": query, "fields": ["text", "section^0.5", "file_name^0.5"]}}}},
        })["hits"]["hits"]
        knn = self.client.search(index=self.index, body={
            "size": n, "_source": src,
            "query": {"knn": {"embedding": {"vector": vector, "k": n, "filter": flt}}},
        })["hits"]["hits"]

        fused: dict[str, dict] = {}
        for hits in (bm25, knn):
            for rank, h in enumerate(hits):
                d = fused.setdefault(h["_id"], {**h["_source"], "score": 0.0})
                d["score"] += 1 / (RRF_K + rank + 1)
        return sorted(fused.values(), key=lambda d: d["score"], reverse=True)[:k]
