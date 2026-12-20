from unittest.mock import Mock

import httpx
import pytest
from groq import DefaultHttpxClient, Groq

from evals.report_dataset import ReportEvalCase, ReportEvalDataset
from evals.research_runs import pacing
from evals.research_runs.batch import find_completed_cases, run_batch
from evidence_forge.schemas import ResearchTask
from evidence_forge.states import ResearchState, TaskState
from evidence_forge.workflow import ResearchWorkflow


@pytest.mark.parametrize("recorded_status", ["failed", "completed"])
def test_batch_saves_terminal_state_for_resume(tmp_path, recorded_status):
    case = ReportEvalCase(
        case_id="no-evidence",
        question="What was the measured speedup?",
        answerability="none",
        expected_evidence=[],
        expected_facts=[],
        missing_aspects=["The measured speedup."],
    )
    dataset = ReportEvalDataset(version="test", corpus_hashes={}, cases=[case])
    workflow = Mock(spec=ResearchWorkflow)
    workflow.run.return_value = ResearchState(
        question=case.question,
        status=recorded_status,
        tasks=[
            TaskState(
                task_id="task_001",
                status="completed",
                task=ResearchTask(
                    facet="Speedup",
                    question=case.question,
                    search_query="measured speedup",
                ),
            )
        ],
    )
    out_dir = tmp_path / "batch"
    out_dir.mkdir()

    summary = run_batch(
        [case],
        workflow,
        pacing.RequestPacer(),
        {
            "dataset_version": dataset.version,
            "dataset_hash": "test-hash",
            "corpus_hashes": dataset.corpus_hashes,
            "model": "test-model",
        },
        out_dir,
        {},
    )

    path = out_dir / case.case_id / "research.json"
    workflow.run.assert_called_once_with(question=case.question)
    assert summary["pending_cases"] == []
    assert summary["saved_cases"][0]["status"] == recorded_status
    assert summary["saved_cases"][0]["execution_error"] is False
    assert summary["saved_cases"][0]["verified_claims"] == 0
    assert find_completed_cases(tmp_path, dataset, "test-hash") == {case.case_id: path}
    assert find_completed_cases(tmp_path, dataset, "changed-hash") == {}


def test_pacer_applies_to_groq_sdk_retry(monkeypatch):
    pacer = pacing.RequestPacer()
    timestamps = []
    now = 0.0

    def sleep(seconds):
        nonlocal now
        now += seconds

    def respond(request):
        timestamps.append(now)
        if len(timestamps) == 1:
            return httpx.Response(
                429, headers={"Retry-After": "1"}, json={"error": {"message": "test"}}
            )
        return httpx.Response(
            200,
            json={
                "id": "test",
                "object": "chat.completion",
                "created": 0,
                "model": "test",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "test"},
                    }
                ],
            },
        )

    monkeypatch.setattr(pacing, "monotonic", lambda: now)
    monkeypatch.setattr(pacing, "sleep", sleep)
    monkeypatch.setattr("groq._base_client.time.sleep", sleep)
    with Groq(
        api_key="test",
        max_retries=1,
        http_client=DefaultHttpxClient(
            transport=httpx.MockTransport(respond),
            event_hooks={
                "request": [pacer.before_request],
                "response": [pacer.after_response],
            },
        ),
    ) as client:
        client.chat.completions.create(
            model="test", messages=[{"role": "user", "content": "test"}]
        )

    assert pacer.response_statuses == [429, 200]
    assert timestamps == [0.0, pacer.interval_seconds]
