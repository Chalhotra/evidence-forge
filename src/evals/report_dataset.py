from pathlib import Path
from typing import Literal

from pydantic import model_validator

from evidence_forge.ingestion import load_documents
from evidence_forge.schemas import Document, StrictModel


class ExpectedEvidence(StrictModel):
    source_path: str
    text: str


class ReportEvalCase(StrictModel):
    case_id: str
    question: str
    answerability: Literal["full", "partial", "none"]

    expected_evidence: list[ExpectedEvidence]
    expected_facts: list[str]
    missing_aspects: list[str]

    @model_validator(mode="after")
    def validate_case(self):
        if self.answerability == "none":
            if self.expected_facts or self.expected_evidence:
                raise ValueError(
                    "Unanswerable cases cannot have expected facts or evidence."
                )

        elif not self.expected_facts or not self.expected_evidence:
            raise ValueError(
                "Answerable cases require facts and evidence."
            )

        if self.answerability == "full" and self.missing_aspects:
            raise ValueError(
                "Fully answerable cases cannot have missing aspects."
            )

        if self.answerability != "full" and not self.missing_aspects:
            raise ValueError("Missing aspects must be specified.")

        return self


class ReportEvalDataset(StrictModel):
    version: str
    corpus_hashes: dict[str, str]
    cases: list[ReportEvalCase]
    
    
def load_report_dataset(
    dataset_path: Path,
    corpus_path: Path,
) -> ReportEvalDataset:

    dataset = ReportEvalDataset.model_validate_json(
        dataset_path.read_text(encoding="utf-8")
    )
    return validate_report_dataset(dataset, load_documents(corpus_path))


def validate_report_dataset(
    dataset: ReportEvalDataset,
    documents: list[Document],
) -> ReportEvalDataset:
    documents_by_path = {doc.source_path: doc for doc in documents}

    actual_hashes = {
        path: doc.content_hash
        for path, doc in documents_by_path.items()
    }

    if actual_hashes != dataset.corpus_hashes:
        raise ValueError("Evaluation corpus has changed.")

    seen_ids = set()

    for case in dataset.cases:
        if case.case_id in seen_ids:
            raise ValueError(f"Duplicate case ID: {case.case_id}")

        seen_ids.add(case.case_id)

        for evidence in case.expected_evidence:
            document = documents_by_path.get(evidence.source_path)

            if document is None:
                raise ValueError(
                    f"Unknown source: {evidence.source_path}"
                )

            if evidence.text not in document.text:
                raise ValueError(
                    f"Invalid evidence in case {case.case_id}"
                )

    return dataset
