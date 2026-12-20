import json
from pathlib import Path

from evals.report_dataset import ReportEvalCase, ReportEvalDataset
from evals.report_metrics import score_citations
from evals.report_replay import replay_report
from evidence_forge.ingestion import content_hash
from evidence_forge.schemas import Claim, Document, ResolvedCitation

RECORDINGS = Path(__file__).resolve().parents[1] / "evals" / "recordings" / "workflow"


def test_report_replay_scores_task_sections_independently():
    recording = json.loads(
        (RECORDINGS / "bm25-vs-dense-retrieval.json").read_text(encoding="utf-8")
    )
    labels = RECORDINGS / "bm25-vs-dense-retrieval.eval-cases.json"
    dataset = ReportEvalDataset.model_validate_json(labels.read_text(encoding="utf-8"))

    result = replay_report(recording, dataset)

    assert result["llm_calls"] == 0
    assert result["recorded_research"]["llm_calls"] == recording["state"]["llm_calls"]
    assert result["report_case"]["metrics"]["source_recall"] == 1.0
    tasks = {task["title"]: task for task in result["task_cases"]}
    assert tasks["Effectiveness"]["answerability"] == "none"
    assert tasks["Effectiveness"]["metrics"]["source_recall"] is None
    assert tasks["Effectiveness"]["metrics"]["cited_evidence_recall"] is None
    assert tasks["Computational Efficiency"]["metrics"]["source_recall"] == 0.5
    assert tasks["Application Suitability"]["has_sentences"] is False
    assert tasks["Application Suitability"]["metrics"]["source_recall"] == 0.0
    assert tasks["Application Suitability"]["metrics"]["cited_evidence_recall"] == 0.0
    assert tasks["Application Suitability"]["metrics"]["citation_integrity"] is None


def test_cited_evidence_recall_requires_the_expected_span():
    expected = "BM25 accounts for document length."
    unrelated = "BM25 uses term frequency."
    text = f"{unrelated} {expected}"
    document = Document(
        document_id="doc1",
        source_path="doc1.md",
        content_hash=content_hash(text),
        text=text,
    )
    case = ReportEvalCase(
        case_id="bm25-length",
        question="Does BM25 account for document length?",
        answerability="full",
        expected_evidence=[{"source_path": document.source_path, "text": expected}],
        expected_facts=[expected],
        missing_aspects=[],
    )
    documents = {document.document_id: document}
    claim = Claim(statement=unrelated, quote=unrelated, source_id="chunk1")
    citation = ResolvedCitation(
        source_id=claim.source_id,
        document_id=document.document_id,
        source_path=document.source_path,
        content_hash=document.content_hash,
        quote=unrelated,
        start_char=0,
        end_char=len(unrelated),
    )

    metrics = score_citations([(claim, citation)], case, documents)

    assert metrics["citation_integrity"] == 1.0
    assert metrics["source_recall"] == 1.0
    assert metrics["expected_evidence_spans"] == 1
    assert metrics["matched_evidence_spans"] == 0
    assert metrics["cited_evidence_recall"] == 0.0

    matching_claim = claim.model_copy(update={"statement": expected, "quote": text})
    matching_citation = citation.model_copy(
        update={"quote": text, "end_char": len(text)}
    )
    match = (matching_claim, matching_citation)
    metrics = score_citations([match, match], case, documents)
    assert metrics["matched_evidence_spans"] == 1
    assert metrics["cited_evidence_recall"] == 1.0
