import hashlib

import pytest
from pydantic import ValidationError

from evidence_forge.schemas import (
    Claim,
    ReportSection,
    ReportSentence,
    ResearchReport,
    ResolvedCitation,
    VerifiedClaim,
)

def test_valid_report(verified_claim):
    report = ResearchReport(
        question="How does BM25 work?",
        status="completed",
        sections=[
            ReportSection(
                task_id="T001",
                title="BM25 scoring",
                sentences=[
                    ReportSentence(
                        text="BM25 considers document length.",
                        evidence_ids=["E001"],
                    )
                ],
            )
        ],
        evidence={"E001": verified_claim},
    )

    assert report.evidence["E001"] == verified_claim


def test_unknown_evidence_id_rejected(verified_claim):
    with pytest.raises(ValidationError, match="Unknown evidence ID"):
        ResearchReport(
            question="How does BM25 work?",
            status="completed",
            sections=[
                ReportSection(
                    task_id="T001",
                    title="BM25 scoring",
                    sentences=[
                        ReportSentence(
                            text="BM25 considers document length.",
                            evidence_ids=["E999"],
                        )
                    ],
                )
            ],
            evidence={"E001": verified_claim},
        )


@pytest.mark.parametrize(
    "evidence_ids",
    [
        [],
        [""],
        ["   "],
        ["E001", "E001"],
    ],
)
def test_invalid_evidence_ids_rejected(evidence_ids):
    with pytest.raises(ValidationError):
        ReportSentence(
            text="BM25 considers document length.",
            evidence_ids=evidence_ids,
        )


def test_empty_report_section_allowed():
    report = ResearchReport(
        question="How does BM25 work?",
        status="failed",
        sections=[
            ReportSection(
                task_id="T001",
                title="BM25 scoring",
                sentences=[],
            )
        ],
        evidence={},
    )

    assert report.sections[0].sentences == []
