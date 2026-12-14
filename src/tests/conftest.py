import hashlib
from collections.abc import Sequence

import pytest
from pydantic import BaseModel

from evidence_forge.llm import LLMResult
from evidence_forge.schemas import Claim, ResolvedCitation, VerifiedClaim


class FakeLLM:
    def __init__(self, responses: Sequence[BaseModel]):
        self.responses = iter(responses)
        self.calls: list[list[dict[str, str]]] = []

    def generate(self, messages, response_model):
        self.calls.append(messages)
        data = response_model.model_validate(next(self.responses))
        return LLMResult(
            data=data,
            model="fake-model",
            latency_ms=0.0,
            prompt_tokens=100,
            completion_tokens=30,
        )


@pytest.fixture
def fake_llm() -> type[FakeLLM]:
    """Create a client with queued Pydantic responses and a fresh call ledger."""
    return FakeLLM


@pytest.fixture
def verified_claim() -> VerifiedClaim:
    quote = "BM25 accounts for document length."

    return VerifiedClaim(
        claim=Claim(
            statement=quote,
            source_id="chunk_1",
            quote=quote,
        ),
        citation=ResolvedCitation(
            source_id="chunk_1",
            document_id="bm25.md",
            source_path="bm25.md",
            content_hash=hashlib.sha256(quote.encode()).hexdigest(),
            quote=quote,
            start_char=0,
            end_char=len(quote),
        ),
    )
