from unittest.mock import Mock

import pytest

from evidence_forge.errors import LLMUnavailableError
from evidence_forge.llm import LLMClient, LLMResult
from evidence_forge.planner import ResearchPlanner
from evidence_forge.schemas import ResearchPlan, ResearchRequest, ResearchTask


def test_planner_generates_research_plan():
    expected_plan = ResearchPlan(
        tasks=[
            ResearchTask(
                facet="Accuracy",
                question="How accurate is BM25?",
                search_query="BM25 retrieval accuracy",
            )
        ]
    )

    llm = Mock(spec=LLMClient)

    llm.generate.return_value = LLMResult(
        data=expected_plan,
        model="test-model",
        latency_ms=100.0,
        prompt_tokens=50,
        completion_tokens=30,
    )

    planner = ResearchPlanner(llm)

    request = ResearchRequest(question="How accurate is BM25?")

    result = planner.generate(request)

    assert result.data == expected_plan

    llm.generate.assert_called_once()

    arguments = llm.generate.call_args.kwargs

    assert arguments["response_model"] is ResearchPlan

    assert arguments["messages"][-1]["content"] == request.question


def test_llm_error_propagation():
    llm = Mock(spec=LLMClient)
    error = LLMUnavailableError("unavailable")
    llm.generate.side_effect = error
    planner = ResearchPlanner(llm)
    request = ResearchRequest(question="How accurate is BM25?")

    with pytest.raises(LLMUnavailableError, match="unavailable") as exc_info:
        planner.generate(request)

    assert exc_info.value is error
    llm.generate.assert_called_once()
