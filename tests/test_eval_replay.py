import copy
import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from evals.replay import replay_recording
from evals.run import run_evals, save_recording, summarize
from evidence_forge.errors import LLMError
from evidence_forge.schemas import PlanningResult, ResearchPlan, ResearchTask


@pytest.fixture
def recording():
    dataset = [
        {
            "id": "bm25",
            "question": "How does BM25 work?",
            "expected_aspects": {"mechanism": ["ranking"]},
            "max_tasks": 2,
        }
    ]
    plan = ResearchPlan(
        tasks=[
            ResearchTask(
                facet="Mechanism",
                question="How does ranking work?",
                search_query="BM25 ranking",
            )
        ]
    )
    planner = Mock()
    planner.generate.return_value = PlanningResult(plan=plan, method="llm")
    results = run_evals(planner, dataset)
    return {"dataset": dataset, "summary": summarize(results), "cases": results}


def test_recording_round_trip_and_offline_cli(recording, tmp_path):
    path = save_recording(recording, tmp_path)
    loaded = json.loads(path.read_text())
    assert loaded == recording
    assert json.loads((tmp_path / "results.json").read_text()) == recording
    assert replay_recording(loaded) == recording

    # The replay entry point must not even import the Groq SDK or live client.
    script = """
import runpy
import sys
sys.modules['groq'] = None
sys.modules['evidence_forge.llm'] = None
sys.modules['evidence_forge.planner'] = None
runpy.run_module('evals.replay', run_name='__main__')
"""
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src")}
    result = subprocess.run(
        [sys.executable, "-c", script, str(path)],
        env=env,
        text=True,
        capture_output=True,
        check=True,
    )
    assert json.loads(result.stdout) == recording


def test_replay_recomputes_scores_and_validation(recording):
    original = copy.deepcopy(recording)
    recording["cases"][0]["candidate"]["coverage"] = 0.0
    assert replay_recording(recording)["cases"][0]["candidate"]["coverage"] == 1.0

    # Duplicate queries satisfy the schema but fail semantic validation.
    tasks = recording["cases"][0]["plan"]["tasks"]
    tasks.append(copy.deepcopy(tasks[0]))
    replayed = replay_recording(recording)
    assert replayed["cases"][0]["candidate"]["valid"] is False
    assert replayed["summary"]["valid_plan_rate"] == 0.0
    assert original["cases"][0]["candidate"]["valid"] is True


def test_runner_keeps_invalid_plans_and_replay_preserves_generation_errors(recording):
    planner = Mock()
    planner.generate.side_effect = [
        PlanningResult(plan=ResearchPlan(tasks=[]), method="llm"),
        LLMError("generation failed"),
    ]
    dataset = [recording["dataset"][0], {**recording["dataset"][0], "id": "error"}]
    rows = run_evals(planner, dataset)
    assert rows[0]["plan"] == {"tasks": []}
    assert rows[0]["candidate"]["valid"] is False
    replayed = replay_recording({"dataset": dataset, "cases": rows})
    assert replayed["cases"] == rows
    assert replayed["summary"]["failed_cases"] == 1


def test_named_recordings_survive_later_runs(recording, tmp_path):
    first = save_recording(recording, tmp_path)
    changed = {**recording, "note": "second run"}
    second = save_recording(changed, tmp_path)
    assert first != second
    assert json.loads(first.read_text()) == recording
    assert json.loads(second.read_text()) == changed
    assert json.loads((tmp_path / "results.json").read_text()) == changed


def test_legacy_recordings_fail_with_actionable_message(recording):
    with pytest.raises(ValueError, match="no dataset snapshot"):
        replay_recording({"cases": recording["cases"]})
    del recording["cases"][0]["plan"]
    with pytest.raises(ValueError, match="no recorded plan"):
        replay_recording(recording)
