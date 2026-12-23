"""Ответы на все вопросы + черновая оценка той же LLM. Результат в results.csv."""
import csv

from src.modules.evaluation.rag_pipelines.generation import chat, create_pipeline
from src.modules.evaluation.rag_pipelines.simple import DATASET

JUDGE = (
    "Сравни ответ бота с эталонным. Если ключевые факты эталона есть в ответе и нет противоречий, "
    "напиши только ДА. Иначе напиши только НЕТ."
)

pipeline = create_pipeline()
with open(DATASET / "evaluation.csv", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

results = []
for i, row in enumerate(rows, 1):
    answer = pipeline.generate(row["question"])
    verdict = chat(
        pipeline._llm,
        pipeline._llm_model,
        JUDGE,
        f"Вопрос: {row['question']}\nЭталон: {row['answer']}\nОтвет бота: {answer}",
    )
    ok = verdict.upper().startswith("ДА")
    results.append({"верно": "ДА" if ok else "НЕТ", "вопрос": row["question"], "эталон": row["answer"], "ответ": answer})
    print(f"{i}/{len(rows)} {'ДА' if ok else 'НЕТ'}")

with open("results.csv", "w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(results[0]), delimiter=";")
    writer.writeheader()
    writer.writerows(results)
print(f"Верно по оценке LLM: {sum(r['верно'] == 'ДА' for r in results)}/{len(results)}. Подробности в results.csv")
