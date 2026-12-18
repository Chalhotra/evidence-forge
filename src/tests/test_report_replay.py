import json
from pathlib import Path

from evals.report_dataset import ReportEvalDataset
from evals.report_replay import replay_report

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
    assert tasks["Computational Efficiency"]["metrics"]["source_recall"] == 0.5
    assert tasks["Application Suitability"]["has_sentences"] is False
    assert tasks["Application Suitability"]["metrics"]["source_recall"] == 0.0
    assert tasks["Application Suitability"]["metrics"]["citation_integrity"] is None
