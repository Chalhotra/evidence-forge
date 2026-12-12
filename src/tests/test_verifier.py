import pytest
from pydantic import ValidationError

from evidence_forge.claim_verifier import ClaimVerifier
from evidence_forge.errors import LLMOutputError
from evidence_forge.llm import LLMResult
from evidence_forge.schemas import (
    SupportCheck,
    SupportRequest,
    SupportResponse,
    SupportVerdict,
)


class FakeLLMClient:
    def __init__(self, response):
        self.response = response
        self.calls = 0

    def generate(self, messages, response_model):
        self.calls += 1

        return LLMResult(
            data=self.response,
            model="fake-model",
            latency_ms=0.0,
            prompt_tokens=None,
            completion_tokens=None,
        )


@pytest.mark.parametrize(
    "verdict_order",
    [[0, 1], [1, 0]],
    ids=["original-order", "reordered"],
)
def test_batched_verification(verdict_order):
    request = SupportRequest(
        checks=[
            SupportCheck(
                claim_id=0,
                statement="BM25 accounts for document length.",
                evidence="BM25 uses document length normalization.",
            ),
            SupportCheck(
                claim_id=1,
                statement="BM25 requires embeddings.",
                evidence="BM25 does not require embeddings.",
            ),
        ]
    )

    response = SupportResponse(
        verdicts=[
            SupportVerdict(
                claim_id=0,
                status="supported",
                reason="The source establishes length normalization.",
            ),
            SupportVerdict(
                claim_id=1,
                status="contradicted",
                reason="The source explicitly denies this requirement.",
            ),
        ]
    )
    response = SupportResponse(verdicts=[response.verdicts[i] for i in verdict_order])

    llm = FakeLLMClient(response)
    verifier = ClaimVerifier(llm)

    result = verifier.verify(request)

    assert llm.calls == 1
    assert result.data == response
    assert [verdict.claim_id for verdict in result.data.verdicts] == verdict_order


@pytest.mark.parametrize(
    "returned_ids",
    [
        [],
        [0],
        [0, 0, 1],
        [0, 2],
    ],
)
def test_invalid_verdict_ids(returned_ids):
    request = SupportRequest(
        checks=[
            SupportCheck(
                claim_id=i,
                statement="BM25 ranks documents.",
                evidence="BM25 ranks documents.",
            )
            for i in range(2)
        ]
    )

    response = SupportResponse(
        verdicts=[
            SupportVerdict(
                claim_id=i,
                status="supported",
                reason="Directly supported.",
            )
            for i in returned_ids
        ]
    )

    verifier = ClaimVerifier(FakeLLMClient(response))

    with pytest.raises(LLMOutputError):
        verifier.verify(request)


def test_duplicate_input_claim_ids_rejected_before_llm_call():
    request = SupportRequest(
        checks=[
            SupportCheck(
                claim_id=0,
                statement="BM25 ranks documents.",
                evidence="BM25 ranks documents.",
            ),
            SupportCheck(
                claim_id=0,
                statement="BM25 accounts for document length.",
                evidence="BM25 uses document length normalization.",
            ),
        ]
    )
    llm = FakeLLMClient(SupportResponse(verdicts=[]))
    verifier = ClaimVerifier(llm)

    with pytest.raises(ValueError, match="Duplicate input claim IDs"):
        verifier.verify(request)

    assert llm.calls == 0


def test_invalid_verdict_status_rejected_by_pydantic():
    with pytest.raises(ValidationError) as exc_info:
        SupportVerdict(
            claim_id=0,
            status="invalid",
            reason="Directly supported.",
        )

    errors = exc_info.value.errors()
    assert len(errors) == 1
    assert errors[0]["loc"] == ("status",)
    assert errors[0]["type"] == "literal_error"
