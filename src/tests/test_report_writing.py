import json

import pytest
from pydantic import ValidationError

from evidence_forge.reporting import (
    ReportEvidence,
    ReportWriter,
    ResearchTaskEvidence,
    build_candidate_report,
    build_report_messages,
)
from evidence_forge.schemas import ReportDraft, ReportDraftSection, ReportSentence


def test_build_report_messages(verified_claim):
    report_evidence = ReportEvidence(
        question="How does BM25 work?",
        task_evidence=[
            ResearchTaskEvidence(
                task_id="task_001",
                title="BM25",
                question="How does BM25 rank documents?",
                evidence_ids=["E001"],
            )
        ],
        evidence_by_id={"E001": verified_claim},
    )

    messages = build_report_messages(report_evidence)

    payload = json.loads(messages[1]["content"])

    evidence = payload["tasks"][0]["evidence"][0]

    assert evidence["evidence_id"] == "E001"
    assert evidence["statement"] == verified_claim.claim.statement
    assert evidence["quote"] == verified_claim.citation.quote


def test_report_writer(verified_claim, fake_llm):
    report_evidence = ReportEvidence(
        question="How does BM25 work?",
        task_evidence=[
            ResearchTaskEvidence(
                task_id="task_001",
                title="BM25",
                question="How does BM25 rank documents?",
                evidence_ids=["E001"],
            )
        ],
        evidence_by_id={"E001": verified_claim},
    )

    draft = ReportDraft.model_validate(
        {
            "sections": [
                {
                    "task_id": "task_001",
                    "sentences": [
                        {
                            "text": "BM25 considers document length.",
                            "evidence_ids": ["E001"],
                        }
                    ],
                }
            ]
        }
    )
    llm = fake_llm([draft])
    writer = ReportWriter(llm)

    result = writer.generate(report_evidence)

    assert len(result.data.sections) == 1

    sentence = result.data.sections[0].sentences[0]

    assert sentence.evidence_ids == ["E001"]
    assert result.model == "fake-model"
    assert len(llm.calls) == 1
    assert llm.calls[0] == build_report_messages(report_evidence)


def test_task_without_verified_evidence_excluded_from_prompt(verified_claim):
    report_evidence = ReportEvidence(
        question="Compare BM25 and dense retrieval.",
        task_evidence=[
            ResearchTaskEvidence(
                task_id="task_001",
                title="Dense retrieval",
                question="How does dense retrieval work?",
                evidence_ids=[],
            ),
            ResearchTaskEvidence(
                task_id="task_002",
                title="BM25",
                question="How does BM25 rank documents?",
                evidence_ids=["E001"],
            ),
        ],
        evidence_by_id={"E001": verified_claim},
    )

    messages = build_report_messages(report_evidence)
    payload = json.loads(messages[1]["content"])

    assert payload["research_question"] == report_evidence.question
    assert payload["tasks"] == [
        {
            "task_id": "task_002",
            "title": "BM25",
            "question": "How does BM25 rank documents?",
            "evidence": [
                {
                    "evidence_id": "E001",
                    "statement": verified_claim.claim.statement,
                    "quote": verified_claim.citation.quote,
                }
            ],
        }
    ]


@pytest.mark.parametrize("include_task", [False, True], ids=["no-tasks", "empty-task"])
def test_empty_evidence_ledger_rejected_without_model_call(fake_llm, include_task):
    report_evidence = ReportEvidence(
        question="How does BM25 work?",
        task_evidence=[
            ResearchTaskEvidence(
                task_id="task_001",
                title="BM25",
                question="How does BM25 rank documents?",
                evidence_ids=[],
            )
        ]
        if include_task
        else [],
        evidence_by_id={},
    )
    llm = fake_llm([])
    writer = ReportWriter(llm)

    with pytest.raises(ValueError, match="Cannot synthesize a report without evidence"):
        writer.generate(report_evidence)

    assert llm.calls == []


def test_draft_sentence_without_citation_ids_rejected():
    with pytest.raises(ValidationError) as exc_info:
        ReportDraft.model_validate(
            {
                "sections": [
                    {
                        "task_id": "task_001",
                        "sentences": [
                            {
                                "text": "BM25 considers document length.",
                                "evidence_ids": [],
                            }
                        ],
                    }
                ]
            }
        )

    errors = exc_info.value.errors()
    assert len(errors) == 1
    assert errors[0]["loc"] == ("sections", 0, "sentences", 0, "evidence_ids")
    assert errors[0]["type"] == "too_short"


def test_candidate_preserves_empty_task(verified_claim):
    report_evidence = ReportEvidence(
        question="Compare retrieval methods.",
        task_evidence=[
            ResearchTaskEvidence(
                task_id="task_001",
                title="BM25",
                question="How does BM25 work?",
                evidence_ids=["E001"],
            ),
            ResearchTaskEvidence(
                task_id="task_002",
                title="Performance comparison",
                question="Which method performs better?",
                evidence_ids=[],
            ),
        ],
        evidence_by_id={"E001": verified_claim},
    )

    draft = ReportDraft(
        sections=[
            ReportDraftSection(
                task_id="task_001",
                sentences=[
                    ReportSentence(
                        text=verified_claim.claim.statement,
                        evidence_ids=["E001"],
                    )
                ],
            )
        ]
    )

    report = build_candidate_report(
        report_evidence,
        draft,
        status="partial",
    )

    assert len(report.sections) == 2
    assert report.sections[1].title == "Performance comparison"
    assert report.sections[1].sentences == []
    assert report.status == "partial"
    
    
