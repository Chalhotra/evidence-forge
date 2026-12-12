from evidence_forge.errors import LLMOutputError
from evidence_forge.llm import LLMClient, LLMResult
from evidence_forge.prompts import build_support_messages
from evidence_forge.schemas import (
    SupportRequest,
    SupportResponse,
)


class ClaimVerifier:
    def __init__(self, llm: LLMClient):
        self.llm = llm

    def verify(
        self,
        request: SupportRequest,
    ) -> LLMResult[SupportResponse]:

        expected_ids = [
            check.claim_id
            for check in request.checks
        ]

        if len(expected_ids) != len(set(expected_ids)):
            raise ValueError("Duplicate input claim IDs")

        messages = build_support_messages(request)

        result = self.llm.generate(
            messages=messages,
            response_model=SupportResponse,
        )

        returned_ids = [
            verdict.claim_id
            for verdict in result.data.verdicts
        ]

        if sorted(returned_ids) != sorted(expected_ids):
            raise LLMOutputError(
                "Verification response contains missing, "
                "duplicate or unexpected claim IDs"
            )

        return result