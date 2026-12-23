"""Baseline RAG: чанки -> эмбеддинги -> векторный поиск -> ответ LLM."""
import re
from dataclasses import dataclass
from pathlib import Path
from string import Template

from fastembed import TextEmbedding
from openai import OpenAI
from qdrant_client import QdrantClient, models

DATASET = Path(__file__).resolve().parents[3] / "datasets" / "ai_helpdesk"


@dataclass
class Document:
    text: str
    metadata: dict


class SimplePipeline:
    SYSTEM_PROMPT = Template(
        "You are a useful assistant. Use language of the user question for your entire response. "
        "Answer the user's question briefly using only contextual data."
        "\n\nContext (the ONLY source of truth):\n$context"
    )
    EMBEDDING_MODEL = "nomic-ai/nomic-embed-text-v1.5-Q"
    CHUNK_SIZE, OVERLAP = 500, 100  # в символах

    def __init__(self, llm: OpenAI | None = None, llm_model: str = ""):
        self._llm = llm
        self._llm_model = llm_model
        self._client = QdrantClient(":memory:")
        self._model = TextEmbedding(self.EMBEDDING_MODEL)
        self._collection = "simple_rag_eval"

    def split(self, text: str) -> list[str]:
        chunks, start = [], 0
        while start < len(text):
            end = min(start + self.CHUNK_SIZE, len(text))
            if end < len(text):  # режем по пробелу, а не посреди слова
                space = text.rfind(" ", start + self.OVERLAP + 1, end)
                end = space if space != -1 else end
            chunks.append(text[start:end])
            if end == len(text):
                break
            start = end - self.OVERLAP
        return chunks

    def load_data(self) -> int:
        chunks = []
        for path in sorted((DATASET / "data").glob("*.md")):
            for section in re.split(r"(?m)^(?=# )", path.read_text(encoding="utf-8")):
                if not section.strip():
                    continue
                heading = section.splitlines()[0].lstrip("# ").strip()
                chunks += [{"text": t, "file": path.name, "heading": heading} for t in self.split(section)]

        vectors = list(self._model.embed([c["text"] for c in chunks]))
        self._client.create_collection(
            self._collection,
            vectors_config=models.VectorParams(size=len(vectors[0]), distance=models.Distance.COSINE),
        )
        self._client.upsert(
            self._collection,
            [models.PointStruct(id=i, vector=v.tolist(), payload=c) for i, (v, c) in enumerate(zip(vectors, chunks))],
        )
        return len(chunks)

    def retrieve(self, query: str, top_k: int = 5) -> list[Document]:
        vector = next(iter(self._model.embed([query])))
        response = self._client.query_points(self._collection, query=vector.tolist(), limit=top_k)
        return [Document(text=p.payload.pop("text"), metadata=p.payload) for p in response.points]

    def generate(self, query: str, top_k: int = 10) -> str:
        context = "\n\n".join(d.text for d in self.retrieve(query, top_k))
        response = self._llm.chat.completions.create(
            model=self._llm_model,
            temperature=0,
            messages=[
                {"role": "system", "content": self.SYSTEM_PROMPT.substitute(context=context)},
                {"role": "user", "content": query},
            ],
        )
        return response.choices[0].message.content
