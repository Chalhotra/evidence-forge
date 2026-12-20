import json
import sys
from contextlib import nullcontext
from unittest.mock import Mock

import pytest

from evals import report_eval_runner
from evals.report_dataset import ReportEvalCase, ReportEvalDataset
from evals.report_eval_runner import run_case
from evidence_forge.chunker import chunk_document
from evidence_forge.claim_verifier import ClaimVerifier
from evidence_forge.errors import LLMUnavailableError
from evidence_forge.ingestion import load_documents
from evidence_forge.reporting import ReportWriter
from evidence_forge.schemas import (
    Claim,
    ClaimResponse,
    ReportDraft,
    ReportDraftSection,
    ReportSentence,
    ResearchPlan,
    ResearchReport,
    ResearchTask,
    SupportResponse,
    SupportVerdict,
)
from evidence_forge.states import ResearchState, TaskState
from evidence_forge.workflow import ResearchWorkflow


@pytest.mark.parametrize("has_evidence", [True, False], ids=["timeout", "abstention"])
def test_run_case_distinguishes_report_timeout_from_abstention(
    has_evidence, verified_claim
):
    case = ReportEvalCase(
        case_id="test-case",
        question="Does BM25 account for document length?",
        answerability="full",
        expected_evidence=[
            {
                "source_path": verified_claim.citation.source_path,
                "text": verified_claim.citation.quote,
            }
        ],
        expected_facts=[verified_claim.claim.statement],
        missing_aspects=[],
    )
    state = ResearchState(
        question=case.question,
        status="completed",
        llm_calls=3,
        tasks=[
            TaskState(
                task_id="task_001",
                status="completed",
                task=ResearchTask(
                    facet="Document length", question=case.question, search_query="BM25"
                ),
                verified_claims=[verified_claim] if has_evidence else [],
            )
        ],
    )
    workflow = Mock(spec=ResearchWorkflow)
    workflow.run.return_value = state
    writer = Mock(spec=ReportWriter)
    writer.generate.side_effect = LLMUnavailableError("timed out")
    verifier = Mock(spec=ClaimVerifier)

    record, returned_state = run_case(case, workflow, writer, verifier)

    workflow.run.assert_called_once_with(question=case.question)
    verifier.verify.assert_not_called()
    assert returned_state is state
    assert record["case_id"] == case.case_id
    assert record["research_status"] == "completed"
    assert record["llm_calls"] == (4 if has_evidence else 3)
    assert record["latency_ms"] >= 0
    assert record["execution_error"] is has_evidence
    report = ResearchReport.model_validate(record["report"])
    assert report.question == case.question
    assert report.status == "completed"
    assert bool(report.sections[0].sentences) is has_evidence
    assert state.run_trace.report_method == "deterministic"


def test_ablation_cli_records_once_and_reuses_the_same_evidence(
    tmp_path, monkeypatch, fake_llm
):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    quote = "BM25 accounts for document length."
    (corpus / "bm25.md").write_text(quote, encoding="utf-8")
    (document,) = load_documents(corpus)
    (chunk,) = chunk_document(document)
    question = "Does BM25 account for document length?"
    case = ReportEvalCase(
        case_id="test-case",
        question=question,
        answerability="full",
        expected_evidence=[{"source_path": document.source_path, "text": quote}],
        expected_facts=[quote],
        missing_aspects=[],
    )
    dataset = ReportEvalDataset(
        version="1",
        corpus_hashes={document.source_path: document.content_hash},
        cases=[case],
    )
    dataset_path = tmp_path / "dataset.json"
    dataset_path.write_text(dataset.model_dump_json(), encoding="utf-8")
    plan = ResearchPlan(
        tasks=[
            ResearchTask(facet="Length", question=question, search_query="BM25 length")
        ]
    )
    extracted = ClaimResponse(
        claims=[Claim(statement=quote, quote=quote, source_id=chunk.chunk_id)]
    )
    supported = SupportResponse(
        verdicts=[
            SupportVerdict(claim_id=0, status="supported", reason="Direct support")
        ]
    )
    draft = ReportDraft(
        sections=[
            ReportDraftSection(
                task_id="task_001",
                sentences=[
                    ReportSentence(
                        text="Document length affects BM25 scores.",
                        evidence_ids=["E001"],
                    )
                ],
            )
        ]
    )
    first_client = fake_llm([plan, extracted, supported, draft, supported])
    replay_client = fake_llm([draft, supported])
    clients = iter([first_client, replay_client])
    monkeypatch.setenv("LLM_MODEL", "test-model")
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setattr(report_eval_runner, "Groq", lambda **kwargs: nullcontext())
    monkeypatch.setattr(
        report_eval_runner, "GroqLLMClient", lambda **kwargs: next(clients)
    )

    first_output = tmp_path / "first"
    research_path = first_output / "research.json"
    replay_output = tmp_path / "replay"
    for directory, extra_args in (
        (first_output, []),
        (replay_output, ["--research-in", str(research_path)]),
    ):
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "report_eval_runner",
                case.case_id,
                "--dataset",
                str(dataset_path),
                "--corpus",
                str(corpus),
                "--out-dir",
                str(directory),
                *extra_args,
            ],
        )
        report_eval_runner.main()

    assert len(first_client.calls) == 5
    assert len(replay_client.calls) == 2
    assert research_path.read_bytes() == (replay_output / "research.json").read_bytes()
    recording = json.loads(research_path.read_text(encoding="utf-8"))
    assert recording["state"]["llm_calls"] == 3
    assert recording["state"]["run_trace"]["report_method"] is None
    assert recording["retrieved_chunks"][chunk.chunk_id]["source_path"] == "bm25.md"
    result = json.loads((replay_output / "comparison.json").read_text(encoding="utf-8"))
    deterministic = result["arms"]["deterministic"]
    synthesis = result["arms"]["synthesis"]
    assert deterministic["llm_calls"] == 0
    assert synthesis["llm_calls"] == 2
    assert synthesis["method"] == "llm"
    assert synthesis["report"]["evidence"] == deterministic["report"]["evidence"]
    assert synthesis["report"]["sections"] != deterministic["report"]["sections"]
    assert synthesis["metrics"] == deterministic["metrics"]
    assert synthesis["metrics"]["valid_citations"] == 1
    assert synthesis["review"]["facts"] == [{"statement": quote, "covered": None}]
