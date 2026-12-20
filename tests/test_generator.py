from evidence_forge.generator import ClaimGenerator
from evidence_forge.schemas import (
    ClaimRequest,
    ClaimResponse,
    Passage,
)


def test_claim_generator(fake_llm):
    fake_client = fake_llm(
        [
            ClaimResponse.model_validate(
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
        ]
    )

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

    assert len(fake_client.calls) == 1
    assert fake_client.calls[0][0]["role"] == "system"
    assert "What does BM25 do?" in fake_client.calls[0][1]["content"]
