from unittest.mock import Mock, patch

import pytest

from evidence_forge.errors import (
    InvalidResearchPlanError,
    LLMOutputError,
    LLMRequestError,
    LLMUnavailableError,
)
from evidence_forge.llm import LLMClient, LLMResult
from evidence_forge.plan_validation import normalize_query, validate_plan
from evidence_forge.planner import ResearchPlanner
from evidence_forge.schemas import ResearchPlan, ResearchRequest, ResearchTask


def make_task(query: str) -> ResearchTask:
    return ResearchTask(
        facet="Performance",
        question="How does retrieval perform?",
        search_query=query,
    )


def test_normalize_query():
    assert normalize_query("  BM25   Ranking  ") == "bm25 ranking"


def test_empty_plan_rejected():
    plan = ResearchPlan(tasks=[])

    with pytest.raises(InvalidResearchPlanError):
        validate_plan(plan)


def test_duplicate_queries_rejected():
    plan = ResearchPlan(
        tasks=[
            make_task("BM25 ranking"),
            make_task("  bm25   RANKING  "),
        ]
    )

    with pytest.raises(InvalidResearchPlanError):
        validate_plan(plan)


def test_planner_falls_back_on_provider_failure():
    llm = Mock(spec=LLMClient)

    llm.generate.side_effect = LLMUnavailableError("Provider unavailable")

    planner = ResearchPlanner(llm)

    request = ResearchRequest(question="Compare BM25 and dense retrieval.")

    result = planner.generate(request)

    assert result.method == "fallback"
    assert result.fallback_reason == "LLMUnavailableError"
    assert len(result.plan.tasks) == 1

    assert result.plan.tasks[0].search_query == request.question


def test_distinct_queries_passes_validation():
    plan = ResearchPlan(
        tasks=[
            make_task("BM25 ranking"),
            make_task("Dense retrieval accuracy"),
        ]
    )

    validate_plan(plan)


def test_more_than_five_queries_rejected():
    plan = ResearchPlan(
        tasks=[
            make_task("BM25 ranking"),
            make_task("Dense retrieval accuracy"),
            make_task("ranking BM25"),
            make_task("retrieval Dense accuracy"),
            make_task("BM25 accuracy"),
            make_task("accuracy"),
        ]
    )

    with pytest.raises(
        InvalidResearchPlanError,
        match="Expected between 1 and 5 research tasks",
    ):
        validate_plan(plan)


def test_invalid_generated_plan_triggers_fallback():
    llm = Mock(spec=LLMClient)
    llm.generate.return_value = LLMResult(
        data=ResearchPlan(tasks=[]),
        model="test-model",
        latency_ms=100.0,
        prompt_tokens=50,
        completion_tokens=30,
    )
    request = ResearchRequest(question="How accurate is BM25?")

    result = ResearchPlanner(llm).generate(request)

    assert result.method == "fallback"
    assert result.fallback_reason == "InvalidResearchPlanError"
    assert result.plan == ResearchPlan(
        tasks=[
            ResearchTask(
                facet="General research",
                question=request.question,
                search_query=request.question,
            )
        ]
    )
    llm.generate.assert_called_once()


def test_llm_output_error_triggers_fallback():
    llm = Mock(spec=LLMClient)
    llm.generate.side_effect = LLMOutputError("Invalid model output")
    request = ResearchRequest(question="How accurate is BM25?")

    result = ResearchPlanner(llm).generate(request)

    assert result.method == "fallback"
    assert result.fallback_reason == "LLMOutputError"
    assert result.plan == ResearchPlan(
        tasks=[
            ResearchTask(
                facet="General research",
                question=request.question,
                search_query=request.question,
            )
        ]
    )
    llm.generate.assert_called_once()


def test_llm_request_error_propagates():
    llm = Mock(spec=LLMClient)
    error = LLMRequestError("Request rejected")
    llm.generate.side_effect = error
    request = ResearchRequest(question="How accurate is BM25?")

    with patch("evidence_forge.planner.create_fallback_plan") as fallback:
        with pytest.raises(LLMRequestError, match="Request rejected") as exc_info:
            ResearchPlanner(llm).generate(request)

        fallback.assert_not_called()

    assert exc_info.value is error
    llm.generate.assert_called_once()


@pytest.mark.parametrize(
    "prompt_tokens, completion_tokens", [(50, 30), (0, 0), (None, None)]
)
def test_rejected_plan_preserves_metadata(prompt_tokens, completion_tokens):
    llm = Mock(spec=LLMClient)
    llm.generate.return_value = LLMResult(
        data=ResearchPlan(tasks=[]),
        model="test-model",
        latency_ms=123.5,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
    )
    request = ResearchRequest(question="How accurate is BM25?")

    result = ResearchPlanner(llm).generate(request)

    assert result.method == "fallback"
    assert result.fallback_reason == "InvalidResearchPlanError"
    assert result.model == "test-model"
    assert result.latency_ms == 123.5
    assert result.prompt_tokens == prompt_tokens
    assert result.completion_tokens == completion_tokens
    llm.generate.assert_called_once()
