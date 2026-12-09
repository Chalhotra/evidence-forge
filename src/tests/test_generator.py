from evidence_forge.generator import ClaimGenerator
from evidence_forge.llm import LLMResult
from evidence_forge.schemas import (
    ClaimRequest,
    ClaimResponse,
    Passage,
)


class FakeLLMClient:
    def __init__(self):
        self.last_messages = None

    def generate(self, messages, response_model):

        self.last_messages = messages

        data = response_model.model_validate(
            {
                "claims": [
                    {
                        "statement": "BM25 ranks documents.",
                        "source_id": "doc_001",
                        "quote": "BM25 ranks documents.",
                    }
                ]
            }
        )

        return LLMResult(
            data=data,
            model="fake-model",
            latency_ms=0,
            prompt_tokens=10,
            completion_tokens=15,
        )


def test_claim_generator():

    fake_client = FakeLLMClient()

    generator = ClaimGenerator(fake_client)

    request = ClaimRequest(
        question="What does BM25 do?",
        passages=[Passage(source_id="doc_001", text="BM25 ranks documents.")],
    )

    result = generator.generate(request)

    assert isinstance(result.data, ClaimResponse)
    assert len(result.data.claims) == 1
    assert result.data.claims[0].source_id == "doc_001"
    assert result.model == "fake-model"

    assert fake_client.last_messages is not None
    assert fake_client.last_messages[0]["role"] == "system"
    assert "What does BM25 do?" in (fake_client.last_messages[1]["content"])
