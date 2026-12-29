"""SentenceTransformers embeddings, batched, with a persistent cache keyed by (model, text).

The cache is what makes re-syncs cheap: an edited file re-embeds only the chunks whose text changed,
and a renamed or moved file re-embeds nothing.
"""
import hashlib
import threading
from functools import lru_cache

from app.config import Settings
from app.state import State


class Embedder:
    def __init__(self, s: Settings, state: State):
        self.s, self.state = s, state
        self._model = None
        self._lock = threading.Lock()

    @property
    def model(self):
        with self._lock:
            if self._model is None:
                from sentence_transformers import SentenceTransformer

                self._model = SentenceTransformer(self.s.embedding_model)
        return self._model

    @property
    def dim(self) -> int:
        return self.model.get_sentence_embedding_dimension()

    def _key(self, text: str) -> str:
        return hashlib.sha256(f"{self.s.embedding_model}\0{text}".encode()).hexdigest()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        keys = [self._key(t) for t in texts]
        cached = self.state.get_embeddings(keys)
        missing = list({k: t for k, t in zip(keys, texts) if k not in cached}.items())
        if missing:
            vecs = self.model.encode(
                [t for _, t in missing], batch_size=self.s.embedding_batch_size,
                normalize_embeddings=True, show_progress_bar=False,
            )
            new = {k: v.tolist() for (k, _), v in zip(missing, vecs)}
            self.state.put_embeddings(new)
            cached.update(new)
        return [cached[k] for k in keys]

    def embed_query(self, query: str) -> list[float]:
        return list(self._embed_query(query))

    @lru_cache(maxsize=2048)
    def _embed_query(self, query: str) -> tuple[float, ...]:
        # bge models retrieve better when the query (not the passages) carries this instruction
        v = self.model.encode(self.s.query_instruction + query, normalize_embeddings=True, show_progress_bar=False)
        return tuple(v.tolist())


class Reranker:
    """Cross-encoder that reads query and chunk together. It re-orders the hybrid candidates; this is what
    lifts a one-sentence answer out of a chunk whose other text is about something else."""

    def __init__(self, model_name: str):
        self.model_name = model_name
        self._model = None
        self._lock = threading.Lock()

    def scores(self, query: str, passages: list[str]) -> list[float]:
        with self._lock:
            if self._model is None:
                from sentence_transformers import CrossEncoder

                self._model = CrossEncoder(self.model_name)
        return self._model.predict([(query, p) for p in passages], show_progress_bar=False).tolist()
