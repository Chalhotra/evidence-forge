from evidence_forge.llm import LLMClient, LLMResult
from evidence_forge.prompts import build_plan_messages
from evidence_forge.schemas import ResearchPlan, ResearchRequest


class ResearchPlanner:
    def __init__(self, llm: LLMClient):
        self.llm = llm

    def generate(self, request: ResearchRequest) -> LLMResult[ResearchPlan]:
        messages = build_plan_messages(request)

        return self.llm.generate(messages=messages, response_model=ResearchPlan)
