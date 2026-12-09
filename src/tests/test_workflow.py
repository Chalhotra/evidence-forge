from unittest.mock import Mock, call

import pytest

from evidence_forge.errors import LLMOutputError, LLMRequestError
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


@pytest.mark.parametrize("passage_count", [0, 1, 3])
def test_workflow_completes(passage_count):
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

    passages = [
        Passage(
            source_id=f"doc_{index:03d}",
            text="BM25 is a lexical retrieval algorithm.",
        )
        for index in range(passage_count)
    ]
    retriever = StaticRetriever(passages=passages)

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
    assert state.llm_calls == (2 if passages else 1)
    assert len(state.tasks) == 1
    assert state.tasks[0].status == "completed"
    assert state.tasks[0].passages == passages
    assert state.tasks[0].errors == []

    planner.generate.assert_called_once()
    if passages:
        generator.generate.assert_called_once_with(
            ClaimRequest(question="How does BM25 work?", passages=passages)
        )
    else:
        generator.generate.assert_not_called()


def test_failed_batch_followed_by_success_produces_partial_workflow():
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
                ),
                ResearchTask(
                    facet="Scoring",
                    question="How does BM25 account for document length?",
                    search_query="BM25 document length",
                ),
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

    assert len(state.tasks) == 2
    assert state.tasks[0].status == "failed"
    assert state.tasks[0].errors == ["LLMOutputError"]
    assert state.tasks[0].claims == []
    assert state.tasks[1].status == "completed"
    assert state.tasks[1].errors == []
    assert state.tasks[1].claims == [claim]
    assert state.errors == []
    assert state.status == "partial"
    assert state.llm_calls == 3
    assert generator.generate.call_args_list == [
        call(ClaimRequest(question=question, passages=passages)),
        call(
            ClaimRequest(
                question="How does BM25 account for document length?",
                passages=passages,
            )
        ),
    ]


@pytest.mark.parametrize("max_llm_calls", [1, 2])
def test_exhausted_llm_budget(monkeypatch, max_llm_calls):
    monkeypatch.setattr("evidence_forge.workflow.MAX_LLM_CALLS", max_llm_calls)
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
                ),
                ResearchTask(
                    facet="Applications",
                    question="Where is BM25 used?",
                    search_query="BM25 applications",
                ),
            ]
        ),
    )
    passages = [
        Passage(source_id="doc_001", text="BM25 is a retrieval algorithm."),
        Passage(source_id="doc_002", text="BM25 accounts for document length."),
    ]
    claim = Claim(
        statement=passages[0].text,
        source_id=passages[0].source_id,
        quote=passages[0].text,
    )
    generator = Mock(spec=ClaimGenerator)
    generator.generate.return_value = LLMResult(
        data=ClaimResponse(claims=[claim]),
        model="test-model",
        latency_ms=10.0,
        prompt_tokens=20,
        completion_tokens=5,
    )
    workflow = ResearchWorkflow(
        planner=planner,
        retriever=StaticRetriever(passages=passages),
        generator=generator,
    )

    state = workflow.run(question)

    planner.generate.assert_called_once()
    assert state.llm_calls == max_llm_calls
    assert len(state.tasks) == 2
    assert state.tasks[1].status == "skipped"
    assert state.tasks[1].errors == ["LLM budget exhausted"]
    assert state.tasks[1].claims == []

    if max_llm_calls == 1:
        generator.generate.assert_not_called()
        assert state.status == "failed"
        assert state.tasks[0].status == "skipped"
        assert state.tasks[0].errors == ["LLM budget exhausted"]
        assert state.tasks[0].claims == []
    else:
        generator.generate.assert_called_once_with(
            ClaimRequest(question=question, passages=passages)
        )
        assert state.status == "partial"
        assert state.tasks[0].status == "completed"
        assert state.tasks[0].errors == []
        assert state.tasks[0].claims == [claim]


def test_permanent_llm_request_error_skips_subsequent_tasks():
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
                ),
                ResearchTask(
                    facet="Applications",
                    question="Where is BM25 used?",
                    search_query="BM25 applications",
                ),
                ResearchTask(
                    facet="Limitations",
                    question="What are BM25's limitations?",
                    search_query="BM25 limitations",
                ),
            ]
        ),
    )
    passages = [
        Passage(source_id="doc_001", text="BM25 is a retrieval algorithm."),
        Passage(source_id="doc_002", text="BM25 accounts for document length."),
    ]
    retriever = Mock(spec=StaticRetriever)
    retriever.search.return_value = passages
    generator = Mock(spec=ClaimGenerator)
    generator.generate.side_effect = LLMRequestError("Provider rejected request")
    workflow = ResearchWorkflow(
        planner=planner,
        retriever=retriever,
        generator=generator,
    )

    state = workflow.run(question)

    planner.generate.assert_called_once()
    retriever.search.assert_called_once()
    assert retriever.search.call_args.kwargs["query"] == "BM25 algorithm"
    generator.generate.assert_called_once_with(
        ClaimRequest(question=question, passages=passages)
    )
    assert state.status == "failed"
    assert state.llm_calls == 2
    assert state.errors == ["LLMRequestError"]
    assert len(state.tasks) == 3
    assert state.tasks[0].status == "failed"
    assert state.tasks[0].errors == ["LLMRequestError"]
    assert all(task.claims == [] for task in state.tasks)
    for task in state.tasks[1:]:
        assert task.status == "skipped"
        assert task.errors == ["Permanent provider failure"]
        assert task.passages == []
