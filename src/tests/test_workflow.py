from unittest.mock import Mock, call

from evidence_forge.errors import LLMOutputError
from evidence_forge.generator import ClaimGenerator
from evidence_forge.llm import LLMResult
from evidence_forge.planner import ResearchPlanner
from evidence_forge.retriever import StaticRetriever
from evidence_forge.schemas import (
    Claim,
    ClaimRequest,
    ClaimResponse,
    Passage,
    PlanningResult,
    ResearchPlan,
    ResearchTask,
)
from evidence_forge.workflow import ResearchWorkflow


def test_workflow_completes():
    planner = Mock(spec=ResearchPlanner)

    planner.generate.return_value = PlanningResult(
        method="llm",
        plan=ResearchPlan(
            tasks=[
                ResearchTask(
                    facet="Mechanism",
                    question="How does BM25 work?",
                    search_query="BM25 algorithm",
                )
            ]
        ),
    )

    retriever = StaticRetriever(
        passages=[
            Passage(
                source_id="doc_001",
                text="BM25 is a lexical retrieval algorithm.",
            )
        ]
    )

    generator = Mock(spec=ClaimGenerator)

    generator.generate.return_value = LLMResult(
        data=ClaimResponse(claims=[]),
        model="test-model",
        latency_ms=10.0,
        prompt_tokens=20,
        completion_tokens=5,
    )

    workflow = ResearchWorkflow(
        planner=planner,
        retriever=retriever,
        generator=generator,
    )

    state = workflow.run("How does BM25 work?")

    assert state.status == "completed"
    assert state.llm_calls == 2
    assert len(state.tasks) == 1
    assert state.tasks[0].status == "completed"

    planner.generate.assert_called_once()
    generator.generate.assert_called_once()


def test_failed_extraction_followed_by_success_produces_partial_task():
    question = "How does BM25 work?"
    planner = Mock(spec=ResearchPlanner)
    planner.generate.return_value = PlanningResult(
        method="llm",
        plan=ResearchPlan(
            tasks=[
                ResearchTask(
                    facet="Mechanism",
                    question=question,
                    search_query="BM25 algorithm",
                )
            ]
        ),
    )
    passages = [
        Passage(source_id="doc_001", text="BM25 is a retrieval algorithm."),
        Passage(source_id="doc_002", text="BM25 accounts for document length."),
    ]
    claim = Claim(
        statement="BM25 accounts for document length.",
        source_id="doc_002",
        quote="BM25 accounts for document length.",
    )
    generator = Mock(spec=ClaimGenerator)
    generator.generate.side_effect = [
        LLMOutputError("Invalid extraction output"),
        LLMResult(
            data=ClaimResponse(claims=[claim]),
            model="test-model",
            latency_ms=10.0,
            prompt_tokens=20,
            completion_tokens=5,
        ),
    ]
    workflow = ResearchWorkflow(
        planner=planner,
        retriever=StaticRetriever(passages=passages),
        generator=generator,
    )

    state = workflow.run(question)

    assert len(state.tasks) == 1
    task = state.tasks[0]
    assert task.status == "partial"
    assert task.errors == ["LLMOutputError"]
    assert task.claims == [claim]
    assert state.status == "partial"
    assert state.llm_calls == 3
    assert generator.generate.call_args_list == [
        call(ClaimRequest(question=question, passage=passages[0])),
        call(ClaimRequest(question=question, passage=passages[1])),
    ]
