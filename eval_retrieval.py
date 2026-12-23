"""Качество поиска по evaluation.csv. LLM не нужна."""
import csv

from src.modules.evaluation.rag_pipelines.simple import DATASET, SimplePipeline
from src.modules.evaluation.rag_pipelines.advanced import AdvancedPipeline

ALIASES = {"AI-ассистент Zeta": "AI-ассистент Zeta: возможности и ограничения"}
KS = (3, 5, 10)


pipeline = AdvancedPipeline()
print("чанков:", pipeline.load_data())

with open(DATASET / "evaluation.csv", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

recall, full = dict.fromkeys(KS, 0.0), dict.fromkeys(KS, 0)
mrr, misses = 0.0, []
for row in rows:
    gold = {ALIASES.get(h.strip(), h.strip()) for h in row["headings"].split(";")}
    found = [d.metadata["heading"] for d in pipeline.retrieve(row["question"], max(KS))]
    for k in KS:
        hit = gold & set(found[:k])
        recall[k] += len(hit) / len(gold)
        full[k] += hit == gold
    mrr += next((1 / rank for rank, h in enumerate(found, 1) if h in gold), 0)
    if gold - set(found[:5]):
        misses.append((row["question"], gold - set(found[:5])))

n = len(rows)
for k in KS:
    print(f"k={k:<2}  recall={recall[k] / n:.3f}  все разделы найдены={full[k]}/{n}")
print(f"MRR@10={mrr / n:.3f}\n\nПромахи при k=5:")
for question, lost in misses:
    print(f"- {question}\n    не найдено: {', '.join(sorted(lost))}")
