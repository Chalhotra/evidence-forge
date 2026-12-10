# 🐶 bhali shing :yum:
import bm25s

from typing import Protocol

from evidence_forge.schemas import Chunk, Passage
from evidence_forge.tokenization import tokenize


class Retriever(Protocol):
    def search(
        self,
        query: str,
        limit: int,
    ) -> list[Passage]: ...


class StaticRetriever:
    def __init__(self, passages: list[Passage]):
        self.passages = passages

    def search(
        self,
        query: str,
        limit: int,
    ) -> list[Passage]:
        return self.passages[:limit]
    
class BM25Retriever:
    def __init__(self, chunks: list[Chunk]):
        self._chunks: list[Chunk] = []
        tokenized_corpus: list[list[str]] = []

        for chunk in chunks:
            tokens = tokenize(chunk.text)

            if not tokens:
                continue

            self._chunks.append(chunk)
            tokenized_corpus.append(tokens)

        if not tokenized_corpus:
            raise ValueError(
                "Cannot build a BM25 index without searchable chunks."
            )

        self._index = bm25s.BM25(
            method="lucene",
            k1=1.5,
            b=0.75,
        )

        self._index.index(tokenized_corpus)

    def search(
        self,
        query: str,
        limit: int,
    ) -> list[Passage]:
        if limit <= 0:
            return []

        query_tokens = list(dict.fromkeys(tokenize(query)))

        if not query_tokens:
            return []

        indices, scores = self._index.retrieve(
            [query_tokens],
            k=min(limit, len(self._chunks)),
        )

        passages: list[Passage] = []

        for index, score in zip(
            indices[0],
            scores[0],
            strict=True,
        ):
            if score <= 0:
                continue

            chunk = self._chunks[int(index)]

            passages.append(
                Passage(
                    source_id=chunk.chunk_id,
                    text=chunk.text,
                )
            )

        return passages
