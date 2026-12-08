from evidence_forge.fallback_plan import create_fallback_plan
from evidence_forge.llm import LLMClient, LLMResult
from evidence_forge.plan_validation import validate_plan
from evidence_forge.prompts import build_plan_messages
from evidence_forge.schemas import PlanningResult, ResearchPlan, ResearchRequest
from evidence_forge.errors import (LLMOutputError, LLMUnavailableError, LLMRequestError, InvalidResearchPlanError)
import logging

logger = logging.getLogger(__name__)

class ResearchPlanner:
    def __init__(self, llm: LLMClient):
        self.llm = llm

    def generate(self, request: ResearchRequest) -> PlanningResult:
        messages = build_plan_messages(request)
        result: LLMResult[ResearchPlan] | None = None
        try:
            result = self.llm.generate(messages=messages, response_model=ResearchPlan)
            
            validate_plan(result.data)
            
            
        except (LLMUnavailableError,
            LLMOutputError,
            InvalidResearchPlanError) as exc:
            logger.warning("Using fallback planner | reason=%s",
                type(exc).__name__,)
            
            fallback = create_fallback_plan(request=request)
            
            validate_plan(fallback)
            return PlanningResult(
                plan=fallback,
                method="fallback",
                fallback_reason=type(exc).__name__,
                model=result.model if result else None,
                latency_ms=result.latency_ms if result else None,
                prompt_tokens=result.prompt_tokens if result else None,
                completion_tokens=(
                    result.completion_tokens if result else None
                ),
            )
        return PlanningResult(
            plan=result.data,
            method="llm",
            model=result.model,
            latency_ms=result.latency_ms,
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens,
        )
                