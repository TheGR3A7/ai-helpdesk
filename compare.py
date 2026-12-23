"""Шаг 4: две модели эмбеддингов x две нарезки."""
import csv

from src.modules.evaluation.rag_pipelines.advanced import AdvancedPipeline
from src.modules.evaluation.rag_pipelines.simple import DATASET, SimplePipeline

ALIASES = {"AI-ассистент Zeta": "AI-ассистент Zeta: возможности и ограничения"}
E5 = "intfloat/multilingual-e5-large"


class Prefixed:
    """E5 ждёт пометки 'query: ' у вопросов и 'passage: ' у документов."""

    def __init__(self, model, prefix):
        self.model, self.prefix = model, prefix

    def embed(self, texts):
        return self.model.embed([self.prefix + t for t in texts])


def build(cls, model_name):
    pipeline = type(cls.__name__, (cls,), {"EMBEDDING_MODEL": model_name})()
    model = pipeline._model
    if model_name == E5:
        pipeline._model = Prefixed(model, "passage: ")
    pipeline.load_data()
    if model_name == E5:
        pipeline._model = Prefixed(model, "query: ")
    return pipeline


with open(DATASET / "evaluation.csv", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

print(f"{'модель':<8}{'нарезка':<10}{'R@3':>7}{'R@5':>7}{'R@10':>7}{'MRR':>7}")
for label, model_name in (("nomic", SimplePipeline.EMBEDDING_MODEL), ("e5", E5)):
    for split_label, cls in (("простая", SimplePipeline), ("заголовки", AdvancedPipeline)):
        pipeline = build(cls, model_name)
        recall, mrr = {3: 0.0, 5: 0.0, 10: 0.0}, 0.0
        for row in rows:
            gold = {ALIASES.get(h.strip(), h.strip()) for h in row["headings"].split(";")}
            found = [d.metadata["heading"] for d in pipeline.retrieve(row["question"], 10)]
            for k in recall:
                recall[k] += len(gold & set(found[:k])) / len(gold)
            mrr += next((1 / r for r, h in enumerate(found, 1) if h in gold), 0)
        n = len(rows)
        print(f"{label:<8}{split_label:<10}" + "".join(f"{v / n:>7.3f}" for v in (*recall.values(), mrr)))
