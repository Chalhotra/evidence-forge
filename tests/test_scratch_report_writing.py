import json
from unittest.mock import Mock

from pydantic import TypeAdapter

from evidence_forge.schemas import ResearchTask
from evidence_forge.scratch import scratch_report_writing
from evidence_forge.states import ResearchState, TaskState


def test_blocked_recording_skips_report_writing(
    tmp_path, monkeypatch, capsys, verified_claim
):
    state = ResearchState(
        question="How does BM25 work?",
        llm_blocked=True,
        tasks=[
            TaskState(
                task_id="task_001",
                task=ResearchTask(
                    facet="Mechanism",
                    question="How does BM25 work?",
                    search_query="BM25 mechanism",
                ),
                verified_claims=[verified_claim],
            )
        ],
    )
    recording = tmp_path / "blocked.json"
    recording.write_text(
        json.dumps(
            {"state": TypeAdapter(ResearchState).dump_python(state, mode="json")}
        ),
        encoding="utf-8",
    )
    original = recording.read_bytes()
    monkeypatch.setattr("sys.argv", ["scratch_report_writing", str(recording)])
    provider = Mock()
    load_env = Mock()
    monkeypatch.setattr(scratch_report_writing, "Groq", provider)
    monkeypatch.setattr(scratch_report_writing, "load_dotenv", load_env)

    scratch_report_writing.main()

    assert "further LLM requests are blocked" in capsys.readouterr().out
    provider.assert_not_called()
    load_env.assert_not_called()
    assert recording.read_bytes() == original
