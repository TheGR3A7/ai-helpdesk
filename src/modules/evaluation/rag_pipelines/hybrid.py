"""Шаг 5: e5 (по смыслу) + BM25 (по словам), объединение через RRF."""
import re

from fastembed import SparseTextEmbedding
from qdrant_client import models

from .advanced import AdvancedPipeline
from .simple import DATASET, Document

MODELS = DATASET.parents[2] / ".models"


class HybridPipeline(AdvancedPipeline):
    EMBEDDING_MODEL = "intfloat/multilingual-e5-large"
    PREFETCH = 20  # сколько кандидатов берёт каждый из двух поисков

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._bm25 = SparseTextEmbedding(
            "Qdrant/bm25", language="russian", cache_dir=str(MODELS) if MODELS.exists() else None
        )

    def load_data(self) -> int:
        chunks = self.make_chunks()
        texts = [c["text"] for c in chunks]
        dense = self._model.embed(["passage: " + t for t in texts])
        sparse = self._bm25.embed(texts)
        points = [
            models.PointStruct(
                id=i,
                vector={"dense": d.tolist(), "bm25": models.SparseVector(**s.as_object())},
                payload=c,
            )
            for i, (c, d, s) in enumerate(zip(chunks, dense, sparse))
        ]
        self._client.create_collection(
            self._collection,
            vectors_config={"dense": models.VectorParams(size=len(points[0].vector["dense"]), distance=models.Distance.COSINE)},
            sparse_vectors_config={"bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)},
        )
        self._client.upsert(self._collection, points)
        return len(points)

    def make_chunks(self) -> list[dict]:
        chunks = []
        for path in sorted((DATASET / "data").glob("*.md")):
            for section in re.split(r"(?m)^(?=# )", path.read_text(encoding="utf-8")):
                if section.strip():
                    heading = section.splitlines()[0].lstrip("# ").strip()
                    chunks += [{"text": t, "file": path.name, "heading": heading} for t in self.split(section)]
        return chunks

    def _queries(self, query: str):
        dense = next(iter(self._model.embed(["query: " + query]))).tolist()
        sparse = models.SparseVector(**next(iter(self._bm25.query_embed(query))).as_object())
        return dense, sparse

    def retrieve(self, query: str, top_k: int = 5) -> list[Document]:
        dense, sparse = self._queries(query)
        response = self._client.query_points(
            self._collection,
            prefetch=[
                models.Prefetch(query=dense, using="dense", limit=self.PREFETCH),
                models.Prefetch(query=sparse, using="bm25", limit=self.PREFETCH),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=top_k,
        )
        return [Document(text=p.payload.pop("text"), metadata=p.payload) for p in response.points]


class DensePipeline(HybridPipeline):
    """Только e5, для сравнения."""

    def retrieve(self, query: str, top_k: int = 5) -> list[Document]:
        response = self._client.query_points(self._collection, query=self._queries(query)[0], using="dense", limit=top_k)
        return [Document(text=p.payload.pop("text"), metadata=p.payload) for p in response.points]
