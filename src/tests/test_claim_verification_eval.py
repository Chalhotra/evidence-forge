import pytest

from evals.claim_verification.eval_claim_verification import (
    calculate_metrics,
    run_evals,
)
from evals.claim_verification.lexical_baseline import lexical_support
from evidence_forge.claim_verifier import ClaimVerifier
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
        self.requests = []

    def generate(self, messages, response_model):
        self.requests.append(
            SupportRequest.model_validate_json(messages[-1]["content"])
        )

        return LLMResult(
            data=self.response,
            model="fake-model",
            latency_ms=0.0,
            prompt_tokens=None,
            completion_tokens=None,
        )


@pytest.mark.parametrize(
    ("statement", "evidence", "expected"),
    [
        (
            "BM25 ranks documents.",
            "BM25 ranks documents.",
            True,
        ),
        (
            "Timeout is 50 seconds.",
            "Timeout is 15 seconds.",
            False,
        ),
        (
            "BM25 requires embeddings.",
            "BM25 does not require embeddings.",
            False,
        ),
    ],
)
def test_lexical_support(statement, evidence, expected):
    assert lexical_support(statement, evidence) == expected


def test_verification_metrics():
    results = [
        {"expected": "supported", "accepted": True},
        {"expected": "supported", "accepted": False},
        {"expected": "contradicted", "accepted": True},
        {
            "expected": "insufficient_evidence",
            "accepted": False,
        },
    ]

    metrics = calculate_metrics(results, "accepted")

    assert metrics["true_positives"] == 1
    assert metrics["true_negatives"] == 1
    assert metrics["false_positives"] == 1
    assert metrics["false_negatives"] == 1
    assert metrics["accuracy"] == 0.5
    assert metrics["false_acceptance_rate"] == 0.5
    assert metrics["false_rejection_rate"] == 0.5


@pytest.mark.parametrize(
    "include_valid_case", [True, False], ids=["mixed", "all-invalid"]
)
def test_invalid_citations_never_reach_semantic_verification(include_valid_case):
    dataset = [
        {
            "id": "unknown_source",
            "statement": "BM25 ranks documents.",
            "evidence": "BM25 ranks documents.",
            "source_id": "nonexistent",
            "expected": "unknown_source",
        },
        {
            "id": "fabricated_quote",
            "statement": "BM25 requires embeddings.",
            "evidence": "BM25 ranks documents.",
            "quote": "BM25 requires embeddings.",
            "expected": "quote_not_found",
        },
    ]
    verdicts = []
    expected_requests = []

    if include_valid_case:
        dataset.append(
            {
                "id": "valid_claim",
                "statement": "BM25 ranks documents.",
                "evidence": "BM25 ranks documents.",
                "expected": "supported",
            }
        )
        verdicts.append(
            SupportVerdict(
                claim_id=2,
                status="supported",
                reason="The evidence directly states the claim.",
            )
        )
        expected_requests.append(
            SupportRequest(
                checks=[
                    SupportCheck(
                        claim_id=2,
                        statement="BM25 ranks documents.",
                        evidence="BM25 ranks documents.",
                    )
                ]
            )
        )

    llm = FakeLLMClient(SupportResponse(verdicts=verdicts))

    report = run_evals(ClaimVerifier(llm), dataset)

    assert llm.requests == expected_requests
    assert len(report["calls"]) == len(expected_requests)
    for row, expected_status in zip(
        report["cases"][:2], ["unknown_source", "quote_not_found"]
    ):
        assert row["citation_status"] == expected_status
        assert row["llm_status"] == "not_called"
        assert row["llm_accepted"] is False
        assert row["error"] is None

    if include_valid_case:
        assert report["cases"][2]["llm_status"] == "supported"
        assert report["cases"][2]["llm_accepted"] is True
