import json
from unittest.mock import Mock

import pytest

from evidence_forge import main


@pytest.mark.parametrize(
    ("verdict", "expected_method", "expected_reason"),
    [
        ("supported", "llm", None),
        ("insufficient_evidence", "deterministic", "unsupported_statements"),
        (None, "deterministic", "no_verified_evidence"),
    ],
)
def test_cli_exports_trace(
    tmp_path, monkeypatch, capsys, fake_llm, verdict, expected_method, expected_reason
):
    question = "Does BM25 account for document length?"
    quote = "BM25 accounts for document length."
    paraphrase = "BM25 considers document length when ranking."
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "bm25.txt").write_text(quote, encoding="utf-8")
    trace_path = tmp_path / "traces" / "run.json"
    monkeypatch.setattr(
        "sys.argv",
        [
            "evidence-forge",
            question,
            "--corpus",
            str(corpus),
            "--trace-out",
            str(trace_path),
        ],
    )
    task = {"facet": "Length", "question": question, "search_query": "BM25"}
    claim = {
        "statement": quote,
        "source_id": f"bm25.txt:0:{len(quote)}",
        "quote": quote,
    }
    support = {"claim_id": 0, "status": "supported", "reason": "Test verdict."}
    section = {
        "task_id": "task_001",
        "sentences": [{"text": paraphrase, "evidence_ids": ["E001"]}],
    }
    responses = [{"tasks": [task]}]
    if verdict is None:
        responses.append({"claims": []})
    else:
        responses.extend(
            [
                {"claims": [claim]},
                {"verdicts": [support]},
                {"sections": [section]},
                {"verdicts": [dict(support, status=verdict)]},
            ]
        )
    llm = fake_llm(responses)
    monkeypatch.setattr(main, "load_dotenv", Mock())
    monkeypatch.setattr(main, "Groq", Mock())
    monkeypatch.setattr(main, "GroqLLMClient", Mock(return_value=llm))
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setenv("LLM_MODEL", "fake-model")

    main.main()

    stdout = capsys.readouterr().out
    assert stdout.startswith(f"# {question}\n")
    if verdict is None:
        assert "**Research status:** completed" in stdout
        assert "*Insufficient verified evidence.*" in stdout
    else:
        expected_sentence = paraphrase if expected_method == "llm" else quote
        assert f"- {expected_sentence} [E001]" in stdout
    raw_trace = trace_path.read_text(encoding="utf-8")
    assert quote not in raw_trace
    assert question not in raw_trace
    trace = json.loads(raw_trace)
    assert trace["status"] == "completed"
    assert trace["llm_calls"] == len(llm.calls) == len(responses)
    assert trace["report_method"] == expected_method
    assert trace["report_fallback_reason"] == expected_reason
    assert trace["wall_time_ms"] > 0
    assert trace["events"][-1]["stage"] == "markdown_rendering"
    if verdict is None:
        assert [event["stage"] for event in trace["events"]] == [
            "planning",
            "retrieval",
            "claim_extraction",
            "citation_verification",
            "markdown_rendering",
        ]
        return
    claim_verification = next(
        event for event in trace["events"] if event["stage"] == "claim_verification"
    )
    synthesis_payload = json.loads(llm.calls[3][1]["content"])
    assert synthesis_payload["tasks"][0]["task_id"] == claim_verification["task_id"]
    assert claim_verification["counts"] == {"checked": 1, "supported": 1}
    assert claim_verification["prompt_tokens"] == 100


def test_cli_trace_path_is_optional(monkeypatch):
    monkeypatch.setattr("sys.argv", ["evidence-forge", "What is BM25?"])

    assert main.parse_args().trace_out is None
