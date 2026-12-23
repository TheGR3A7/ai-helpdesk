"""Задать вопрос боту. Нужен запущенный сервер LM Studio и файл .env."""
from src.modules.evaluation.rag_pipelines.generation import create_pipeline

pipeline = create_pipeline()
while question := input("\nВопрос (Enter — выход): ").strip():
    print(pipeline.generate(question))
