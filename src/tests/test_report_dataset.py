import json

import pytest
from pydantic import ValidationError

from evals.report_dataset import load_report_dataset
from evidence_forge.ingestion import content_hash


def write_dataset(path, payload):
    path.write_text(json.dumps(payload), encoding="utf-8")


@pytest.fixture
def report_dataset_files(tmp_path):
    corpus_path = tmp_path / "corpus"
    corpus_path.mkdir()
    source_path = "bm25.md"
    quote = "BM25 ranks documents using lexical matches."
    document_text = f"# BM25\n\n{quote}\n"
    (corpus_path / source_path).write_text(document_text, encoding="utf-8")

    payload = {
        "version": "1.0.0",
        "corpus_hashes": {source_path: content_hash(document_text)},
        "cases": [
            {
                "case_id": "report_001",
                "question": "How does BM25 rank documents?",
                "answerability": "full",
                "expected_evidence": [{"source_path": source_path, "text": quote}],
                "expected_facts": ["BM25 is a lexical ranking method."],
                "missing_aspects": [],
            }
        ],
    }
    dataset_path = tmp_path / "report_dataset.json"
    write_dataset(dataset_path, payload)
    return dataset_path, corpus_path, payload


def test_load_report_dataset(report_dataset_files):
    dataset_path, corpus_path, payload = report_dataset_files

    dataset = load_report_dataset(dataset_path, corpus_path)

    assert dataset.model_dump(mode="json") == payload


def test_duplicate_case_ids_are_rejected(report_dataset_files):
    dataset_path, corpus_path, payload = report_dataset_files
    duplicate = {**payload["cases"][0], "question": "Is BM25 a lexical ranker?"}
    payload["cases"].append(duplicate)
    write_dataset(dataset_path, payload)

    with pytest.raises(ValueError, match="Duplicate case ID: report_001"):
        load_report_dataset(dataset_path, corpus_path)


def test_incorrect_quotation_is_rejected(report_dataset_files):
    dataset_path, corpus_path, payload = report_dataset_files
    evidence = payload["cases"][0]["expected_evidence"][0]
    evidence["text"] = "BM25 ranks documents using vector similarity."
    write_dataset(dataset_path, payload)

    with pytest.raises(ValueError, match="Invalid evidence in case report_001"):
        load_report_dataset(dataset_path, corpus_path)


def test_changed_corpus_hash_is_rejected(report_dataset_files):
    dataset_path, corpus_path, _ = report_dataset_files
    document_path = corpus_path / "bm25.md"
    with document_path.open("a", encoding="utf-8") as document:
        document.write("\nAdditional notes.\n")

    with pytest.raises(ValueError, match=r"Evaluation corpus has changed\."):
        load_report_dataset(dataset_path, corpus_path)


def test_unanswerable_case_with_expected_facts_is_rejected(report_dataset_files):
    dataset_path, corpus_path, payload = report_dataset_files
    payload["cases"][0].update(
        question="What default k1 does this corpus recommend?",
        answerability="none",
        expected_evidence=[],
        expected_facts=["The recommended k1 is 1.2."],
        missing_aspects=["The recommended k1 value."],
    )
    write_dataset(dataset_path, payload)

    with pytest.raises(
        ValidationError, match="Unanswerable cases cannot have expected facts"
    ):
        load_report_dataset(dataset_path, corpus_path)
