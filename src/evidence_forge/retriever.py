# 🐶 bhali shing :yum:
from typing import Protocol

from evidence_forge.schemas import Passage


class Retriever(Protocol):
    def search(
        self,
        query: str,
        limit: int,
    ) -> list[Passage]:
        ...


class StaticRetriever:
    def __init__(self, passages: list[Passage]):
        self.passages = passages

    def search(
        self,
        query: str,
        limit: int,
    ) -> list[Passage]:
        return self.passages[:limit]