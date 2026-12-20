from dataclasses import replace
from unittest.mock import Mock

import pytest

from evidence_forge.claim_verifier import ClaimVerifier
from evidence_forge.errors import LLMOutputError, LLMRequestError, LLMUnavailableError
from evidence_forge.generator import ClaimGenerator
from evidence_forge.ingestion import content_hash
from evidence_forge.llm import LLMClient, LLMResult
from evidence_forge.planner import ResearchPlanner
from evidence_forge.render_markdown import render_markdown
from evidence_forge.reporting import ReportWriter, generate_report
from evidence_forge.retriever import BM25Retriever
from evidence_forge.schemas import (
    Chunk,
    CitationVerdict,
    Claim,
    ClaimRequest,
    ClaimResponse,
    Document,
    Passage,
    PlanningResult,
    ResearchPlan,
    ResearchTask,
    SupportResponse,
    SupportVerdict,
)
from evidence_forge.states import ResearchState, TaskState
from evidence_forge.workflow import ResearchWorkflow


@pytest.fixture
def evidence_context():
    prefix = "Overview.\n"
    evidence = "BM25 does not require neural embeddings."
    document_text = prefix + evidence + "\n"

    document = Document(
        document_id="bm25_document",
        source_path="sources/bm25.md",
        content_hash=content_hash(document_text),
        text=document_text,
    )

    chunk = Chunk(
        chunk_id="bm25_chunk_001",
        document_id=document.document_id,
        source_path=document.source_path,
        text=evidence,
        start_char=len(prefix),
        end_char=len(prefix) + len(evidence),
    )

    passage = Passage(
        source_id=chunk.chunk_id,
        text=chunk.text,
    )

    return document, chunk, passage


@pytest.fixture
def workflow_with_llm(evidence_context):
    document, chunk, passage = evidence_context
    llm = Mock(spec=LLMClient)
    retriever = Mock(spec=BM25Retriever)
    retriever.search.return_value = [passage]
    workflow = ResearchWorkflow(
        planner=ResearchPlanner(llm),
        retriever=retriever,
        generator=ClaimGenerator(llm),
        verifier=ClaimVerifier(llm),
        chunks_by_id={chunk.chunk_id: chunk},
        documents_by_id={document.document_id: document},
    )
    data = [
        ResearchPlan(
            tasks=[
                ResearchTask(
                    facet=facet,
                    question=f"What are BM25's {facet.lower()}?",
                    search_query=f"BM25 {facet.lower()}",
                )
                for facet in ("Mechanisms", "Requirements", "Applications")
            ]
        ),
        ClaimResponse(
            claims=[
                Claim(
                    statement=passage.text,
                    source_id=passage.source_id,
                    quote=passage.text,
                )
            ]
        ),
        SupportResponse(
            verdicts=[
                SupportVerdict(
                    claim_id=0,
                    status="supported",
                    reason="Directly supported by the quotation.",
                )
            ]
        ),
    ]
    results = [
        LLMResult(
            data=response,
            model="test-model",
            latency_ms=0.0,
            prompt_tokens=None,
            completion_tokens=None,
        )
        for response in data
    ]
    return workflow, llm, results


@pytest.mark.parametrize(
    "has_passages", [False, True], ids=["no-passages", "no-claims"]
)
def test_clean_abstention_is_completed_with_empty_report(
    workflow_with_llm, has_passages
):
    workflow, llm, (plan, claims, _) = workflow_with_llm
    responses = [plan]
    if has_passages:
        empty_claims = replace(claims, data=ClaimResponse(claims=[]))
        responses.extend([empty_claims] * len(plan.data.tasks))
    else:
        workflow.retriever.search.return_value = []
    llm.generate.side_effect = responses

    state = workflow.run("What was the measured BM25 speedup?")
    report = generate_report(state, ReportWriter(llm), ClaimVerifier(llm))

    assert state.status == report.status == "completed"
    assert state.llm_calls == llm.generate.call_count == len(responses)
    assert all(task.status == "completed" for task in state.tasks)
    assert report.evidence == {}
    assert all(not section.sentences for section in report.sections)
    markdown = render_markdown(report)
    assert "**Research status:** completed" in markdown
    assert "Insufficient verified evidence." in markdown


@pytest.mark.parametrize(
    ("stage", "prior_success"),
    [
        ("planning", False),
        ("generation", False),
        ("verification", False),
        ("generation", True),
        ("verification", True),
    ],
)
def test_request_error_blocks_workflow_immediately(
    workflow_with_llm, stage, prior_success
):
    workflow, llm, (plan, claims, support) = workflow_with_llm
    responses = [] if stage == "planning" else [plan]
    if prior_success:
        responses.extend([claims, support])
    if stage == "verification":
        responses.append(claims)
    responses.append(LLMRequestError("Provider rejected request"))
    llm.generate.side_effect = responses
    workflow._execute_task = Mock(wraps=workflow._execute_task)

    state = workflow.run("How does BM25 work?")

    assert state.llm_blocked is True
    assert state.errors == ["LLMRequestError"]
    assert state.llm_calls == len(responses) == llm.generate.call_count
    assert state.status == ("partial" if prior_success else "failed")
    attempted_tasks = 0 if stage == "planning" else 1 + int(prior_success)
    assert workflow._execute_task.call_count == attempted_tasks
    assert workflow.retriever.search.call_count == attempted_tasks
    if stage == "planning":
        assert state.planning_result is None
        assert state.tasks == []
        return

    failed_index = int(prior_success)
    assert state.tasks[failed_index].status == "failed"
    assert state.tasks[failed_index].errors == ["LLMRequestError"]
    assert state.tasks[failed_index].verified_claims == []
    for task in state.tasks[failed_index + 1 :]:
        assert task.status == "skipped"
        assert task.errors == ["Permanent provider failure"]
        assert task.passages == []
        assert task.claims == []
    if prior_success:
        assert state.tasks[0].status == "completed"
        assert len(state.tasks[0].verified_claims) == 1


@pytest.mark.parametrize("stage", ["generation", "verification"])
@pytest.mark.parametrize("error_type", [LLMOutputError, LLMUnavailableError])
def test_recoverable_errors_allow_subsequent_tasks(
    workflow_with_llm, stage, error_type
):
    workflow, llm, (plan, claims, support) = workflow_with_llm
    responses = [plan]
    if stage == "verification":
        responses.append(claims)
    responses.extend(
        [error_type("Recoverable failure"), claims, support, claims, support]
    )
    llm.generate.side_effect = responses

    state = workflow.run("How does BM25 work?")

    assert state.llm_blocked is False
    assert state.errors == []
    assert state.status == "partial"
    assert state.llm_calls == len(responses) == llm.generate.call_count
    assert [task.status for task in state.tasks] == ["failed", "completed", "completed"]
    assert state.tasks[0].errors == [error_type.__name__]
    assert workflow.retriever.search.call_count == 3


@pytest.mark.parametrize("method", ["_execute_task", "_verify_task_claims"])
def test_blocked_state_stops_task_entry_points(workflow_with_llm, method):
    workflow, llm, (plan, _, _) = workflow_with_llm
    task = TaskState(task_id="task_001", task=plan.data.tasks[0])
    state = ResearchState(
        question="How does BM25 work?", tasks=[task], llm_blocked=True, llm_calls=4
    )

    getattr(workflow, method)(task, state)

    assert state.llm_calls == 4
    assert task.status == "skipped"
    assert task.errors == ["Permanent provider failure"]
    assert task.citation_verdicts == []
    workflow.retriever.search.assert_not_called()
    llm.generate.assert_not_called()


def test_blocked_state_prevents_planning(workflow_with_llm, monkeypatch):
    workflow, llm, _ = workflow_with_llm
    state = ResearchState(question="How does BM25 work?", llm_blocked=True)
    monkeypatch.setattr("evidence_forge.workflow.ResearchState", lambda **kwargs: state)

    result = workflow.run(state.question)

    assert result is state
    assert state.status == "failed"
    assert state.llm_calls == 0
    workflow.retriever.search.assert_not_called()
    llm.generate.assert_not_called()


@pytest.mark.parametrize(
    ("statement", "support_status", "expected_status"),
    [
        pytest.param(
            "Neural embeddings are not a requirement for BM25.",
            "supported",
            "completed",
            id="supported-claim",
        ),
        pytest.param(
            "BM25 requires neural embeddings.",
            "contradicted",
            "failed",
            id="contradicted-claim",
        ),
    ],
)
def test_workflow_handles_semantic_verdict(
    evidence_context,
    statement,
    support_status,
    expected_status,
):
    document, chunk, passage = evidence_context

    question = "Does BM25 require neural embeddings?"

    research_task = ResearchTask(
        facet="Embedding requirements",
        question=question,
        search_query="BM25 neural embeddings",
    )

    planner = Mock(spec=ResearchPlanner)
    planner.generate.return_value = PlanningResult(
        method="llm",
        plan=ResearchPlan(tasks=[research_task]),
    )

    retriever = BM25Retriever(chunks=[chunk])

    claim = Claim(
        statement=statement,
        source_id=chunk.chunk_id,
        quote="BM25 does not require neural embeddings.",
    )

    generator = Mock(spec=ClaimGenerator)
    generator.generate.return_value = LLMResult(
        data=ClaimResponse(claims=[claim]),
        model="test-model",
        latency_ms=0.0,
        prompt_tokens=None,
        completion_tokens=None,
    )

    verifier_llm = Mock(spec=LLMClient)
    verifier_llm.generate.return_value = LLMResult(
        data=SupportResponse(
            verdicts=[
                SupportVerdict(
                    claim_id=0,
                    status=support_status,
                    reason=(
                        "The quotation explicitly states that BM25 "
                        "does not require neural embeddings."
                    ),
                )
            ]
        ),
        model="test-model",
        latency_ms=0.0,
        prompt_tokens=None,
        completion_tokens=None,
    )

    verifier = ClaimVerifier(llm=verifier_llm)

    workflow = ResearchWorkflow(
        planner=planner,
        retriever=retriever,
        generator=generator,
        verifier=verifier,
        chunks_by_id={chunk.chunk_id: chunk},
        documents_by_id={document.document_id: document},
    )

    state = workflow.run(question)

    assert state.status == expected_status
    assert state.errors == []
    assert state.llm_calls == 3
    assert len(state.tasks) == 1

    task = state.tasks[0]

    assert task.task == research_task
    assert task.status == expected_status
    assert task.errors == []

    assert task.passages == [passage]
    assert task.claims == [claim]
    assert task.citation_verdicts == [CitationVerdict(claim=claim, status="valid")]
    assert task.support_verdicts == verifier_llm.generate.return_value.data.verdicts

    citation = task.resolved_citations[0]
    assert citation.source_id == chunk.chunk_id
    assert citation.document_id == document.document_id
    assert citation.source_path == document.source_path
    assert citation.content_hash == document.content_hash
    assert citation.quote == claim.quote
    assert citation.start_char == chunk.start_char
    assert citation.end_char == chunk.end_char
    assert document.text[citation.start_char : citation.end_char] == claim.quote

    if support_status == "supported":
        assert len(task.verified_claims) == 1
        verified = task.verified_claims[0]

        assert verified.claim == claim
        assert verified.citation == citation
    else:
        assert task.verified_claims == []

    planner.generate.assert_called_once()
    generator.generate.assert_called_once_with(
        ClaimRequest(question=question, passages=[passage])
    )
    verifier_llm.generate.assert_called_once()


def test_workflow_rejects_quote_not_found(evidence_context):
    document, chunk, passage = evidence_context
    question = "Does BM25 require neural embeddings?"

    research_task = ResearchTask(
        facet="Embedding requirements",
        question=question,
        search_query="BM25 neural embeddings",
    )
    planner = Mock(spec=ResearchPlanner)
    planner.generate.return_value = PlanningResult(
        method="llm",
        plan=ResearchPlan(tasks=[research_task]),
    )

    claim = Claim(
        statement="BM25 requires neural embeddings.",
        source_id=chunk.chunk_id,
        quote="BM25 requires neural embeddings.",
    )
    generator = Mock(spec=ClaimGenerator)
    generator.generate.return_value = LLMResult(
        data=ClaimResponse(claims=[claim]),
        model="test-model",
        latency_ms=0.0,
        prompt_tokens=None,
        completion_tokens=None,
    )

    verifier_llm = Mock(spec=LLMClient)
    verifier_llm.generate.side_effect = AssertionError(
        "Semantic verification must not run for an invalid citation"
    )
    workflow = ResearchWorkflow(
        planner=planner,
        retriever=BM25Retriever(chunks=[chunk]),
        generator=generator,
        verifier=ClaimVerifier(llm=verifier_llm),
        chunks_by_id={chunk.chunk_id: chunk},
        documents_by_id={document.document_id: document},
    )

    state = workflow.run(question)

    assert state.status == "failed"
    assert state.errors == []
    assert state.llm_calls == 2
    assert len(state.tasks) == 1

    task = state.tasks[0]
    assert task.task == research_task
    assert task.status == "failed"
    assert task.errors == []
    assert task.passages == [passage]
    assert task.claims == [claim]
    assert task.citation_verdicts == [
        CitationVerdict(claim=claim, status="quote_not_found")
    ]
    assert task.support_verdicts == []
    assert task.verified_claims == []

    planner.generate.assert_called_once()
    generator.generate.assert_called_once_with(
        ClaimRequest(question=question, passages=[passage])
    )
    verifier_llm.generate.assert_not_called()


def test_workflow_rejects_stale_chunk_provenance(evidence_context):
    document, chunk, passage = evidence_context
    updated_text = "New introduction.\n" + document.text
    updated_document = Document(
        document_id=document.document_id,
        source_path=document.source_path,
        content_hash=content_hash(updated_text),
        text=updated_text,
    )
    question = "Does BM25 require neural embeddings?"

    research_task = ResearchTask(
        facet="Embedding requirements",
        question=question,
        search_query="BM25 neural embeddings",
    )
    planner = Mock(spec=ResearchPlanner)
    planner.generate.return_value = PlanningResult(
        method="llm",
        plan=ResearchPlan(tasks=[research_task]),
    )

    claim = Claim(
        statement="Neural embeddings are not a requirement for BM25.",
        source_id=chunk.chunk_id,
        quote="BM25 does not require neural embeddings.",
    )
    generator = Mock(spec=ClaimGenerator)
    generator.generate.return_value = LLMResult(
        data=ClaimResponse(claims=[claim]),
        model="test-model",
        latency_ms=0.0,
        prompt_tokens=None,
        completion_tokens=None,
    )

    verifier_llm = Mock(spec=LLMClient)
    verifier_llm.generate.side_effect = AssertionError(
        "Semantic verification must not run after provenance resolution fails"
    )
    workflow = ResearchWorkflow(
        planner=planner,
        retriever=BM25Retriever(chunks=[chunk]),
        generator=generator,
        verifier=ClaimVerifier(llm=verifier_llm),
        chunks_by_id={chunk.chunk_id: chunk},
        documents_by_id={updated_document.document_id: updated_document},
    )

    state = workflow.run(question)

    assert state.status == "failed"
    assert state.errors == []
    assert state.llm_calls == 2
    assert len(state.tasks) == 1

    task = state.tasks[0]
    assert task.task == research_task
    assert task.status == "failed"
    assert task.errors == ["Provenance resolution failed for claim 0: ValueError"]
    assert task.passages == [passage]
    assert task.claims == [claim]
    assert task.citation_verdicts == [CitationVerdict(claim=claim, status="valid")]
    assert task.support_verdicts == []
    assert task.verified_claims == []

    planner.generate.assert_called_once()
    generator.generate.assert_called_once_with(
        ClaimRequest(question=question, passages=[passage])
    )
    verifier_llm.generate.assert_not_called()


# def test_failed_batch_followed_by_success_produces_partial_workflow():
#     question = "How does BM25 work?"
#     planner = Mock(spec=ResearchPlanner)
#     planner.generate.return_value = PlanningResult(
#         method="llm",
#         plan=ResearchPlan(
#             tasks=[
#                 ResearchTask(
#                     facet="Mechanism",
#                     question=question,
#                     search_query="BM25 algorithm",
#                 ),
#                 ResearchTask(
#                     facet="Scoring",
#                     question="How does BM25 account for document length?",
#                     search_query="BM25 document length",
#                 ),
#             ]
#         ),
#     )
#     passages = [
#         Passage(source_id="doc_001", text="BM25 is a retrieval algorithm."),
#         Passage(source_id="doc_002", text="BM25 accounts for document length."),
#     ]
#     claim = Claim(
#         statement="BM25 accounts for document length.",
#         source_id="doc_002",
#         quote="BM25 accounts for document length.",
#     )
#     generator = Mock(spec=ClaimGenerator)
#     generator.generate.side_effect = [
#         LLMOutputError("Invalid extraction output"),
#         LLMResult(
#             data=ClaimResponse(claims=[claim]),
#             model="test-model",
#             latency_ms=10.0,
#             prompt_tokens=20,
#             completion_tokens=5,
#         ),
#     ]
#     workflow = ResearchWorkflow(
#         planner=planner,
#         retriever=StaticRetriever(passages=passages),
#         generator=generator,
#     )

#     state = workflow.run(question)

#     assert len(state.tasks) == 2
#     assert state.tasks[0].status == "failed"
#     assert state.tasks[0].errors == ["LLMOutputError"]
#     assert state.tasks[0].claims == []
#     assert state.tasks[1].status == "completed"
#     assert state.tasks[1].errors == []
#     assert state.tasks[1].claims == [claim]
#     assert state.errors == []
#     assert state.status == "partial"
#     assert state.llm_calls == 3
#     assert generator.generate.call_args_list == [
#         call(ClaimRequest(question=question, passages=passages)),
#         call(
#             ClaimRequest(
#                 question="How does BM25 account for document length?",
#                 passages=passages,
#             )
#         ),
#     ]


# @pytest.mark.parametrize("max_llm_calls", [1, 2])
# def test_exhausted_llm_budget(monkeypatch, max_llm_calls):
#     monkeypatch.setattr("evidence_forge.workflow.MAX_LLM_CALLS", max_llm_calls)
#     question = "How does BM25 work?"
#     planner = Mock(spec=ResearchPlanner)
#     planner.generate.return_value = PlanningResult(
#         method="llm",
#         plan=ResearchPlan(
#             tasks=[
#                 ResearchTask(
#                     facet="Mechanism",
#                     question=question,
#                     search_query="BM25 algorithm",
#                 ),
#                 ResearchTask(
#                     facet="Applications",
#                     question="Where is BM25 used?",
#                     search_query="BM25 applications",
#                 ),
#             ]
#         ),
#     )
#     passages = [
#         Passage(source_id="doc_001", text="BM25 is a retrieval algorithm."),
#         Passage(source_id="doc_002", text="BM25 accounts for document length."),
#     ]
#     claim = Claim(
#         statement=passages[0].text,
#         source_id=passages[0].source_id,
#         quote=passages[0].text,
#     )
#     generator = Mock(spec=ClaimGenerator)
#     generator.generate.return_value = LLMResult(
#         data=ClaimResponse(claims=[claim]),
#         model="test-model",
#         latency_ms=10.0,
#         prompt_tokens=20,
#         completion_tokens=5,
#     )
#     workflow = ResearchWorkflow(
#         planner=planner,
#         retriever=StaticRetriever(passages=passages),
#         generator=generator,
#     )

#     state = workflow.run(question)

#     planner.generate.assert_called_once()
#     assert state.llm_calls == max_llm_calls
#     assert len(state.tasks) == 2
#     assert state.tasks[1].status == "skipped"
#     assert state.tasks[1].errors == ["LLM budget exhausted"]
#     assert state.tasks[1].claims == []

#     if max_llm_calls == 1:
#         generator.generate.assert_not_called()
#         assert state.status == "failed"
#         assert state.tasks[0].status == "skipped"
#         assert state.tasks[0].errors == ["LLM budget exhausted"]
#         assert state.tasks[0].claims == []
#     else:
#         generator.generate.assert_called_once_with(
#             ClaimRequest(question=question, passages=passages)
#         )
#         assert state.status == "partial"
#         assert state.tasks[0].status == "completed"
#         assert state.tasks[0].errors == []
#         assert state.tasks[0].claims == [claim]


# def test_permanent_llm_request_error_skips_subsequent_tasks():
#     question = "How does BM25 work?"
#     planner = Mock(spec=ResearchPlanner)
#     planner.generate.return_value = PlanningResult(
#         method="llm",
#         plan=ResearchPlan(
#             tasks=[
#                 ResearchTask(
#                     facet="Mechanism",
#                     question=question,
#                     search_query="BM25 algorithm",
#                 ),
#                 ResearchTask(
#                     facet="Applications",
#                     question="Where is BM25 used?",
#                     search_query="BM25 applications",
#                 ),
#                 ResearchTask(
#                     facet="Limitations",
#                     question="What are BM25's limitations?",
#                     search_query="BM25 limitations",
#                 ),
#             ]
#         ),
#     )
#     passages = [
#         Passage(source_id="doc_001", text="BM25 is a retrieval algorithm."),
#         Passage(source_id="doc_002", text="BM25 accounts for document length."),
#     ]
#     retriever = Mock(spec=StaticRetriever)
#     retriever.search.return_value = passages
#     generator = Mock(spec=ClaimGenerator)
#     generator.generate.side_effect = LLMRequestError("Provider rejected request")
#     workflow = ResearchWorkflow(
#         planner=planner,
#         retriever=retriever,
#         generator=generator,
#     )

#     state = workflow.run(question)

#     planner.generate.assert_called_once()
#     retriever.search.assert_called_once()
#     assert retriever.search.call_args.kwargs["query"] == "BM25 algorithm"
#     generator.generate.assert_called_once_with(
#         ClaimRequest(question=question, passages=passages)
#     )
#     assert state.status == "failed"
#     assert state.llm_calls == 2
#     assert state.errors == ["LLMRequestError"]
#     assert len(state.tasks) == 3
#     assert state.tasks[0].status == "failed"
#     assert state.tasks[0].errors == ["LLMRequestError"]
#     assert all(task.claims == [] for task in state.tasks)
#     for task in state.tasks[1:]:
#         assert task.status == "skipped"
#         assert task.errors == ["Permanent provider failure"]
#         assert task.passages == []
