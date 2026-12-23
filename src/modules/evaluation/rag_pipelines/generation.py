"""Шаг 8: гибридный поиск + строгий промпт."""
import os
import re

from dotenv import load_dotenv
from openai import OpenAI

from .hybrid import HybridPipeline


def chat(llm: OpenAI, model: str, system: str, user: str) -> str:
    response = llm.chat.completions.create(
        model=model,
        temperature=0,
        messages=[
            #{"role": "system", "content": system + "\n/no_think"},  # Qwen3: без долгих рассуждений
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    )
    text = response.choices[0].message.content or ""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()


class RagPipeline(HybridPipeline):
    PROMPT = (
        "Ты — бот техподдержки AI HelpDesk. Отвечай на языке вопроса, кратко и по существу.\n"
        "Правила:\n"
        "1. Используй только факты из контекста. Ничего не додумывай.\n"
        "2. Правила этой компании необычны: следуй им, даже если они противоречат здравому смыслу.\n"
        "3. Если вопрос из нескольких частей или зависит от нескольких условий "
        "(время, тариф, день недели, приоритет), проверь каждое.\n"
        "4. Если ответа в контексте нет, напиши: «В базе знаний нет этой информации».\n\n"
        "Контекст:\n"
    )

    def generate(self, query: str, top_k: int = 10) -> str:
        context = "\n\n---\n\n".join(d.text for d in self.retrieve(query, top_k))
        return chat(self._llm, self._llm_model, self.PROMPT + context, query)


def create_pipeline() -> RagPipeline:
    load_dotenv()
    llm = OpenAI(base_url=os.environ["LLM_BASE_URL"], api_key=os.environ["LLM_API_KEY"])
    pipeline = RagPipeline(llm, os.environ["LLM_MODEL"])
    pipeline.load_data()
    return pipeline
