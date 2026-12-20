import json

from evals.one_call_report import CitedReportDraft, CitedSectionDraft, compare
from evals.report_dataset import ReportEvalCase
from evidence_forge.schemas import Chunk, Claim, Document, Passage, ResearchTask
from evidence_forge.states import ResearchState, TaskState


def test_one_call_uses_saved_passages_and_rejects_inexact_citations(
    verified_claim, fake_llm
):
    claim = verified_claim.claim
    citation = verified_claim.citation
    case = ReportEvalCase(
        case_id="test",
        question="Does BM25 account for length?",
        answerability="full",
        expected_evidence=[{"source_path": citation.source_path, "text": claim.quote}],
        expected_facts=["Private grading label"],
        missing_aspects=[],
    )
    doc = Document(
        document_id=citation.document_id,
        source_path=citation.source_path,
        content_hash=citation.content_hash,
        text=claim.quote,
    )
    chunk = Chunk(
        chunk_id=claim.source_id,
        document_id=doc.document_id,
        source_path=doc.source_path,
        text=doc.text,
        start_char=0,
        end_char=len(doc.text),
    )
    passage = Passage(source_id=chunk.chunk_id, text=chunk.text)
    state = ResearchState(
        question=case.question,
        status="completed",
        llm_calls=3,
        tasks=[
            TaskState(
                task_id="task_001",
                task=ResearchTask(
                    facet="Length", question=case.question, search_query="bm25 length"
                ),
                passages=[passage],
                verified_claims=[
                    verified_claim.model_copy(
                        update={
                            "claim": claim.model_copy(
                                update={"statement": "Saved verified statement"}
                            )
                        }
                    )
                ],
            )
        ],
    )
    with state.run_trace.measure("planning", llm_call=1):
        pass
    wrong_quote = Claim(
        statement=claim.statement, source_id=claim.source_id, quote="Inexact quote."
    )
    llm = fake_llm(
        [
            CitedReportDraft(
                sections=[
                    CitedSectionDraft(task_id="task_001", claims=[claim, wrong_quote])
                ]
            )
        ]
    )

    result = compare(
        case,
        {"model": "fake-model", "dataset_hash": "test"},
        state,
        {chunk.chunk_id: chunk},
        {doc.document_id: doc},
        llm,
    )

    (messages,) = llm.calls
    payload = json.loads(messages[1]["content"])
    assert payload == {
        "question": case.question,
        "tasks": [
            {
                "task_id": "task_001",
                "question": case.question,
                "passages": [passage.model_dump()],
            }
        ],
    }
    assert result["verified_claims"]["post_retrieval_llm_calls"] == 2
    direct = result["one_call"]
    assert direct["post_retrieval_llm_calls"] == 1
    assert direct["total_llm_calls_including_shared_plan"] == 2
    assert direct["metrics"]["citation_integrity"] == 0.5
    assert direct["metrics"]["source_recall"] == 1.0
    assert direct["metrics"]["cited_evidence_recall"] == 1.0
    assert len(direct["report"]["sections"][0]["sentences"]) == 1
    assert [check["status"] for check in direct["citation_checks"]] == [
        "valid",
        "quote_not_found",
    ]
