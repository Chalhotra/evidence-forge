from evidence_forge.reporting import (
    ReportEvidence,
    ResearchTaskEvidence,
    aggregate_evidence,
    build_deterministic_report,
)
from evidence_forge.schemas import ResearchTask
from evidence_forge.states import ResearchState, TaskState


def test_aggregate_evidence(verified_claim):
    state = ResearchState(
        question="Compare retrieval methods.",
        tasks=[
            TaskState(
                task_id="task_003",
                task=ResearchTask(
                    facet="BM25",
                    question="How does BM25 work?",
                    search_query="BM25 ranking",
                ),
                verified_claims=[verified_claim],
            ),
            TaskState(
                task_id="task_005",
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

    assert [task.task_id for task in report_evidence.task_evidence] == [
        "task_003",
        "task_005",
    ]
    assert len(report_evidence.evidence_by_id) == 2

    assert report_evidence.task_evidence[0].evidence_ids == ["E001"]
    assert report_evidence.task_evidence[1].evidence_ids == ["E002"]

    assert report_evidence.evidence_by_id["E001"] == verified_claim


def test_aggregate_empty_task():
    state = ResearchState(
        question="How does BM25 work?",
        tasks=[
            TaskState(
                task_id="task_001",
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
                task_id="task_001",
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
                task_id="task_001",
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
                task_id="task_001",
                task=ResearchTask(
                    facet="BM25",
                    question="How does BM25 work?",
                    search_query="BM25 ranking",
                ),
                verified_claims=[verified_claim],
            ),
            TaskState(
                task_id="task_002",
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


def test_deterministic_report(verified_claim):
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

    report = build_deterministic_report(
        report_evidence,
        status="completed",
    )

    sentence = report.sections[0].sentences[0]

    assert sentence.text == verified_claim.claim.statement
    assert sentence.evidence_ids == ["E001"]
    assert report.evidence["E001"] == verified_claim
    assert report.status == "completed"


def test_report_preserves_empty_section():
    report_evidence = ReportEvidence(
        question="How does BM25 work?",
        task_evidence=[
            ResearchTaskEvidence(
                task_id="task_001",
                title="BM25",
                question="How does BM25 rank documents?",
                evidence_ids=[],
            )
        ],
        evidence_by_id={},
    )

    report = build_deterministic_report(
        report_evidence,
        status="failed",
    )

    assert report.status == "failed"
    assert len(report.sections) == 1
    assert report.sections[0].sentences == []
    assert report.evidence == {}


def test_report_preserves_mixed_sections_and_partial_status(verified_claim):
    report_evidence = ReportEvidence(
        question="Compare BM25 and dense retrieval.",
        task_evidence=[
            ResearchTaskEvidence(
                task_id="task_001",
                title="BM25",
                question="How does BM25 rank documents?",
                evidence_ids=["E001"],
            ),
            ResearchTaskEvidence(
                task_id="task_002",
                title="Dense retrieval",
                question="How does dense retrieval rank documents?",
                evidence_ids=[],
            ),
        ],
        evidence_by_id={"E001": verified_claim},
    )

    report = build_deterministic_report(report_evidence, status="partial")

    assert report.status == "partial"
    assert report.question == report_evidence.question
    assert [section.task_id for section in report.sections] == ["task_001", "task_002"]
    assert [section.title for section in report.sections] == ["BM25", "Dense retrieval"]
    assert len(report.sections[0].sentences) == 1
    assert report.sections[0].sentences[0].text == verified_claim.claim.statement
    assert report.sections[0].sentences[0].evidence_ids == ["E001"]
    assert report.sections[1].sentences == []
    assert report.evidence == {"E001": verified_claim}


def test_identical_inputs_produce_equal_reports(verified_claim):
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

    first_report = build_deterministic_report(report_evidence, status="completed")
    second_report = build_deterministic_report(report_evidence, status="completed")

    assert first_report == second_report
