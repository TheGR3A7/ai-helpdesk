"""Шаг 6: гибридный поиск берёт кандидатов, cross-encoder пересортировывает их."""
from fastembed.rerank.cross_encoder import TextCrossEncoder

from .hybrid import MODELS, HybridPipeline
from .simple import Document


class RerankPipeline(HybridPipeline):
    CANDIDATES = 20

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._reranker = TextCrossEncoder(
            "jinaai/jina-reranker-v2-base-multilingual",
            cache_dir=str(MODELS) if MODELS.exists() else None,
        )

    def retrieve(self, query: str, top_k: int = 5) -> list[Document]:
        documents = super().retrieve(query, self.CANDIDATES)
        scores = self._reranker.rerank(query, [d.text for d in documents])
        ranked = sorted(zip(scores, documents), key=lambda pair: pair[0], reverse=True)
        return [document for _, document in ranked[:top_k]]
