import json

import pytest
from pydantic import ValidationError

from evidence_forge.claim_verifier import ClaimVerifier
from evidence_forge.config import MAX_LLM_CALLS
from evidence_forge.errors import LLMOutputError
from evidence_forge.reporting import (
    ReportWriter,
    aggregate_evidence,
    build_deterministic_report,
    generate_report,
)
from evidence_forge.schemas import (
    ReportDraft,
    ReportDraftSection,
    ReportSentence,
    ResearchTask,
    SupportCheck,
    SupportRequest,
    SupportResponse,
    SupportVerdict,
)
from evidence_forge.states import ResearchState, TaskState


@pytest.mark.parametrize(
    "verdict_order",
    [[0, 1], [1, 0]],
    ids=["original-order", "reordered"],
)
def test_batched_verification(verdict_order, fake_llm):
    request = SupportRequest(
        checks=[
            SupportCheck(
                claim_id=0,
                statement="BM25 accounts for document length.",
                evidence="BM25 uses document length normalization.",
            ),
            SupportCheck(
                claim_id=1,
                statement="BM25 requires embeddings.",
                evidence="BM25 does not require embeddings.",
            ),
        ]
    )

    response = SupportResponse(
        verdicts=[
            SupportVerdict(
                claim_id=0,
                status="supported",
                reason="The source establishes length normalization.",
            ),
            SupportVerdict(
                claim_id=1,
                status="contradicted",
                reason="The source explicitly denies this requirement.",
            ),
        ]
    )
    response = SupportResponse(verdicts=[response.verdicts[i] for i in verdict_order])

    llm = fake_llm([response])
    verifier = ClaimVerifier(llm)

    result = verifier.verify(request)

    assert len(llm.calls) == 1
    assert result.data == response
    assert [verdict.claim_id for verdict in result.data.verdicts] == verdict_order


@pytest.mark.parametrize(
    "returned_ids",
    [
        [],
        [0],
        [0, 0, 1],
        [0, 2],
    ],
)
def test_invalid_verdict_ids(returned_ids, fake_llm):
    request = SupportRequest(
        checks=[
            SupportCheck(
                claim_id=i,
                statement="BM25 ranks documents.",
                evidence="BM25 ranks documents.",
            )
            for i in range(2)
        ]
    )

    response = SupportResponse(
        verdicts=[
            SupportVerdict(
                claim_id=i,
                status="supported",
                reason="Directly supported.",
            )
            for i in returned_ids
        ]
    )

    verifier = ClaimVerifier(fake_llm([response]))

    with pytest.raises(LLMOutputError):
        verifier.verify(request)


def test_duplicate_input_claim_ids_rejected_before_llm_call(fake_llm):
    request = SupportRequest(
        checks=[
            SupportCheck(
                claim_id=0,
                statement="BM25 ranks documents.",
                evidence="BM25 ranks documents.",
            ),
            SupportCheck(
                claim_id=0,
                statement="BM25 accounts for document length.",
                evidence="BM25 uses document length normalization.",
            ),
        ]
    )
    llm = fake_llm([SupportResponse(verdicts=[])])
    verifier = ClaimVerifier(llm)

    with pytest.raises(ValueError, match="Duplicate input claim IDs"):
        verifier.verify(request)

    assert llm.calls == []


def test_invalid_verdict_status_rejected_by_pydantic():
    with pytest.raises(ValidationError) as exc_info:
        SupportVerdict(
            claim_id=0,
            status="invalid",
            reason="Directly supported.",
        )

    errors = exc_info.value.errors()
    assert len(errors) == 1
    assert errors[0]["loc"] == ("status",)
    assert errors[0]["type"] == "literal_error"


@pytest.fixture
def state_with_verified_evidence(verified_claim):
    return ResearchState(
        question="How does document length affect BM25 ranking?",
        status="completed",
        llm_calls=MAX_LLM_CALLS - 2,
        tasks=[
            TaskState(
                task_id="task_001",
                task=ResearchTask(
                    facet="Ranking factors",
                    question="What factors affect BM25 ranking?",
                    search_query="BM25 ranking factors",
                ),
                status="completed",
                verified_claims=[verified_claim],
            ),
            TaskState(
                task_id="task_002",
                task=ResearchTask(
                    facet="Document length",
                    question="Does BM25 consider document length?",
                    search_query="BM25 document length",
                ),
                status="completed",
                verified_claims=[verified_claim],
            ),
        ],
    )


@pytest.fixture
def report_draft():
    return ReportDraft(
        sections=[
            ReportDraftSection(
                task_id="task_001",
                sentences=[
                    ReportSentence(
                        text="BM25 ranks documents solely by length.",
                        evidence_ids=["E001"],
                    )
                ],
            ),
            ReportDraftSection(
                task_id="task_002",
                sentences=[
                    ReportSentence(
                        text="BM25 considers document length.", evidence_ids=["E002"]
                    )
                ],
            ),
        ],
    )


def test_report_keeps_writer_wording_when_all_sentences_are_supported(
    state_with_verified_evidence, report_draft, verified_claim, fake_llm
):
    state = state_with_verified_evidence
    # Keep the verified claim's wording distinct from the original quote.
    verified_claim.claim.statement = "Document length is a factor in BM25 scoring."
    first_sentence = report_draft.sections[0].sentences[0]
    first_sentence.text = "BM25 uses document length when ranking documents."
    expected_draft = report_draft.model_copy(deep=True)
    support_response = SupportResponse(
        verdicts=[
            SupportVerdict(
                claim_id=claim_id,
                status="supported",
                reason="The original quote supports the sentence.",
            )
            for claim_id in (0, 1)
        ]
    )
    llm = fake_llm([report_draft, support_response])

    assert state.llm_calls == MAX_LLM_CALLS - 2

    report = generate_report(state, ReportWriter(llm), ClaimVerifier(llm))

    assert state.llm_calls == MAX_LLM_CALLS
    assert len(llm.calls) == 2
    assert state.run_trace.report_method == "llm"
    assert state.run_trace.report_fallback_reason is None
    assert [event.stage for event in state.run_trace.events] == [
        "synthesis",
        "structural_validation",
        "semantic_verification",
    ]
    assert [
        event.llm_call for event in state.run_trace.events if event.llm_call is not None
    ] == [MAX_LLM_CALLS - 1, MAX_LLM_CALLS]
    assert [section.sentences for section in report.sections] == [
        section.sentences for section in expected_draft.sections
    ]
    assert [section.task_id for section in report.sections] == [
        task.task_id for task in state.tasks
    ]
    request = SupportRequest.model_validate_json(llm.calls[1][1]["content"])
    for check, section in zip(request.checks, expected_draft.sections, strict=True):
        sentence = section.sentences[0]
        assert check.statement == sentence.text
        assert json.loads(check.evidence) == [
            {
                "evidence_id": sentence.evidence_ids[0],
                "quote": verified_claim.citation.quote,
            }
        ]


@pytest.mark.parametrize(
    "evidence_id",
    ["E999", "E002"],
    ids=["unknown-evidence", "evidence-from-other-task"],
)
def test_report_falls_back_before_semantic_verification(
    state_with_verified_evidence, report_draft, fake_llm, evidence_id
):
    state = state_with_verified_evidence
    calls_before_report = state.llm_calls
    expected = build_deterministic_report(
        aggregate_evidence(state), status=state.status
    )
    report_draft.sections[0].sentences[0].evidence_ids = [evidence_id]
    llm = fake_llm([report_draft])

    report = generate_report(state, ReportWriter(llm), ClaimVerifier(llm))

    assert report == expected
    assert len(llm.calls) == 1
    assert state.llm_calls == calls_before_report + 1
    assert state.run_trace.report_method == "deterministic"
    assert state.run_trace.report_fallback_stage == "structural_validation"
    assert state.run_trace.report_fallback_reason == (
        f"Invalid evidence references for {state.tasks[0].task_id}"
    )


@pytest.mark.parametrize(
    "include_first_verdict", [True, False], ids=["unsupported", "missing"]
)
def test_report_falls_back_after_semantic_verification(
    state_with_verified_evidence, report_draft, fake_llm, include_first_verdict
):
    state = state_with_verified_evidence
    calls_before_report = state.llm_calls
    expected = build_deterministic_report(
        aggregate_evidence(state), status=state.status
    )
    verdicts = [
        SupportVerdict(claim_id=1, status="supported", reason="The quote supports it.")
    ]
    if include_first_verdict:
        verdicts.insert(
            0,
            SupportVerdict(
                claim_id=0,
                status="insufficient_evidence",
                reason="The quote does not say that length is the only factor.",
            ),
        )
    llm = fake_llm([report_draft, SupportResponse(verdicts=verdicts)])

    report = generate_report(state, ReportWriter(llm), ClaimVerifier(llm))

    assert report == expected
    assert len(llm.calls) == 2
    assert state.llm_calls == calls_before_report + 2


@pytest.mark.parametrize(
    ("remaining_calls", "llm_blocked"),
    [(1, False), (2, True)],
    ids=["one-call-left", "provider-blocked"],
)
def test_report_skips_synthesis_when_model_calls_are_unavailable(
    state_with_verified_evidence, fake_llm, remaining_calls, llm_blocked
):
    state = state_with_verified_evidence
    calls_before_report = MAX_LLM_CALLS - remaining_calls
    state.llm_calls = calls_before_report
    state.llm_blocked = llm_blocked
    expected = build_deterministic_report(
        aggregate_evidence(state), status=state.status
    )
    llm = fake_llm([])

    report = generate_report(state, ReportWriter(llm), ClaimVerifier(llm))

    assert report == expected
    assert llm.calls == []
    assert state.llm_calls == calls_before_report
    assert state.run_trace.report_method == "deterministic"
    assert state.run_trace.report_fallback_stage == "preflight"
    assert state.run_trace.events == []


def test_report_without_verified_evidence_preserves_empty_sections(
    state_with_verified_evidence, fake_llm
):
    state = state_with_verified_evidence
    state.status = "failed"
    for task in state.tasks:
        task.verified_claims.clear()
        task.status = "failed"
    calls_before_report = state.llm_calls
    expected = build_deterministic_report(
        aggregate_evidence(state), status=state.status
    )
    llm = fake_llm([])

    report = generate_report(state, ReportWriter(llm), ClaimVerifier(llm))

    assert report == expected
    assert [section.title for section in report.sections] == [
        "Ranking factors",
        "Document length",
    ]
    assert [section.sentences for section in report.sections] == [[], []]
    assert llm.calls == []
    assert state.llm_calls == calls_before_report
