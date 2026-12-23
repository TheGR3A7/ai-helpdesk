"""Шаг 5: только e5 против e5 + BM25, на двух нарезках."""
import csv

from src.modules.evaluation.rag_pipelines.hybrid import DensePipeline, HybridPipeline
from src.modules.evaluation.rag_pipelines.simple import DATASET, SimplePipeline

ALIASES = {"AI-ассистент Zeta": "AI-ассистент Zeta: возможности и ограничения"}

with open(DATASET / "evaluation.csv", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

print(f"{'поиск':<8}{'нарезка':<11}{'R@3':>7}{'R@5':>7}{'R@10':>7}{'MRR':>7}")
for label, cls in (("e5", DensePipeline), ("гибрид", HybridPipeline)):
    for split_label, extra in (("простая", {"split": SimplePipeline.split}), ("заголовки", {})):
        pipeline = type(cls.__name__, (cls,), extra)()
        pipeline.load_data()
        recall, mrr = {3: 0.0, 5: 0.0, 10: 0.0}, 0.0
        for row in rows:
            gold = {ALIASES.get(h.strip(), h.strip()) for h in row["headings"].split(";")}
            found = [d.metadata["heading"] for d in pipeline.retrieve(row["question"], 10)]
            for k in recall:
                recall[k] += len(gold & set(found[:k])) / len(gold)
            mrr += next((1 / r for r, h in enumerate(found, 1) if h in gold), 0)
        n = len(rows)
        print(f"{label:<8}{split_label:<11}" + "".join(f"{v / n:>7.3f}" for v in (*recall.values(), mrr)))
