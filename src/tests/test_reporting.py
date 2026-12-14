from evidence_forge.reporting import aggregate_evidence
from evidence_forge.schemas import ResearchTask
from evidence_forge.states import ResearchState, TaskState


def test_aggregate_evidence(verified_claim):
    state = ResearchState(
        question="Compare retrieval methods.",
        tasks=[
            TaskState(
                task_id="bm25",
                task=ResearchTask(
                    facet="BM25",
                    question="How does BM25 work?",
                    search_query="BM25 ranking",
                ),
                verified_claims=[verified_claim],
            ),
            TaskState(
                task_id="dense",
                task=ResearchTask(
                    facet="Dense retrieval",
                    question="How does dense retrieval work?",
                    search_query="dense embeddings",
                ),
                verified_claims=[verified_claim],
            ),
        ],
    )

    report_evidence = aggregate_evidence(state)

    assert len(report_evidence.task_evidence) == 2
    assert len(report_evidence.evidence_by_id) == 2

    assert report_evidence.task_evidence[0].evidence_ids == ["E001"]
    assert report_evidence.task_evidence[1].evidence_ids == ["E002"]

    assert report_evidence.evidence_by_id["E001"] == verified_claim


def test_aggregate_empty_task():
    state = ResearchState(
        question="How does BM25 work?",
        tasks=[
            TaskState(
                task_id="bm25",
                task=ResearchTask(
                    facet="BM25",
                    question="How does BM25 work?",
                    search_query="BM25 ranking",
                ),
                verified_claims=[],
            )
        ],
    )

    report_evidence = aggregate_evidence(state)

    assert len(report_evidence.task_evidence) == 1
    assert report_evidence.task_evidence[0].evidence_ids == []
    assert report_evidence.evidence_by_id == {}


def test_multiple_claims_within_task_receive_distinct_evidence_ids(verified_claim):
    second_claim = verified_claim.model_copy(deep=True)
    second_claim.claim.statement = "Document length is a factor in BM25 scoring."
    state = ResearchState(
        question="How does BM25 work?",
        tasks=[
            TaskState(
                task_id="bm25",
                task=ResearchTask(
                    facet="BM25",
                    question="How does BM25 work?",
                    search_query="BM25 ranking",
                ),
                verified_claims=[verified_claim, second_claim],
            )
        ],
    )

    report_evidence = aggregate_evidence(state)

    assert len(report_evidence.task_evidence) == 1
    evidence_ids = report_evidence.task_evidence[0].evidence_ids
    assert len(evidence_ids) == len(set(evidence_ids)) == 2
    assert report_evidence.evidence_by_id == dict(
        zip(evidence_ids, [verified_claim, second_claim], strict=True)
    )


def test_raw_claims_without_verified_claims_leave_evidence_ledger_empty(verified_claim):
    state = ResearchState(
        question="How does BM25 work?",
        tasks=[
            TaskState(
                task_id="bm25",
                task=ResearchTask(
                    facet="BM25",
                    question="How does BM25 work?",
                    search_query="BM25 ranking",
                ),
                claims=[verified_claim.claim],
                verified_claims=[],
            )
        ],
    )

    report_evidence = aggregate_evidence(state)

    assert report_evidence.evidence_by_id == {}
    assert len(report_evidence.task_evidence) == 1
    assert report_evidence.task_evidence[0].evidence_ids == []


def test_aggregating_same_state_twice_produces_equal_bundles(verified_claim):
    state = ResearchState(
        question="Compare retrieval methods.",
        tasks=[
            TaskState(
                task_id="bm25",
                task=ResearchTask(
                    facet="BM25",
                    question="How does BM25 work?",
                    search_query="BM25 ranking",
                ),
                verified_claims=[verified_claim],
            ),
            TaskState(
                task_id="dense",
                task=ResearchTask(
                    facet="Dense retrieval",
                    question="How does dense retrieval work?",
                    search_query="dense embeddings",
                ),
            ),
        ],
    )

    first_bundle = aggregate_evidence(state)
    second_bundle = aggregate_evidence(state)

    assert first_bundle == second_bundle
