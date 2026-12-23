"""Шаг 3: нарезка по всем заголовкам + путь заголовков в тексте каждого чанка."""
import re

from .simple import SimplePipeline


class AdvancedPipeline(SimplePipeline):
    def split(self, section: str) -> list[str]:
        chunks, path = [], {}
        for part in re.split(r"(?m)^(?=#{1,6} )", section):
            if not part.strip():
                continue
            title, _, body = part.partition("\n")
            level = len(title) - len(title.lstrip("#"))
            path = {k: v for k, v in path.items() if k < level}
            path[level] = title.lstrip("# ").strip()
            crumbs = " > ".join(path.values())
            if body.strip():
                chunks += [f"{crumbs}\n{chunk}" for chunk in super().split(body.strip())]
        return chunks
