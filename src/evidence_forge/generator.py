from evidence_forge.llm import LLMClient, LLMResult
from evidence_forge.prompts import build_claim_messages, build_subquestions
from evidence_forge.schemas import ClaimRequest, ClaimResponse, ResearchPlan, ResearchRequest

class SubquestionsGenerator:
    def __init__(self, llm: LLMClient):
        self.llm = llm

    def generate(self, request: ResearchRequest) -> LLMResult[ResearchPlan]:
        messages = build_subquestions(request)

        return self.llm.generate(
            messages=messages,
            response_model=ResearchPlan
        )


class ClaimGenerator:
    def __init__(self, llm: LLMClient):
        self.llm = llm

    def generate(
        self,
        request: ClaimRequest
    ) -> LLMResult[ClaimResponse]:

        messages = build_claim_messages(request)

        return self.llm.generate(
            messages=messages,
            response_model=ClaimResponse,
        )