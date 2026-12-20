import json
import sys
from pathlib import Path

import pytest

from evals import retrieval
from evals.run import save_recording


def test_default_corpus_evaluates_annotated_dataset(monkeypatch, tmp_path, capsys):
    recording_path = (
        Path(__file__).resolve().parents[1]
        / "src/evals/recordings/workflow/bm25-vs-dense-retrieval.json"
    )
    recording = json.loads(recording_path.read_text(encoding="utf-8"))
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    for document in recording["documents"]:
        (corpus / document["source_path"]).write_bytes(document["text"].encode("utf-8"))

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["retrieval"])
    monkeypatch.setattr(
        retrieval,
        "save_recording",
        lambda report, output_dir: save_recording(report, tmp_path),
    )

    retrieval.main()

    report = json.loads((tmp_path / "results.json").read_text())
    dataset = json.loads(retrieval.DATASET_PATH.read_text())
    assert report["summary"]["total_cases"] == len(dataset)
    assert len(report["cases"]) == len(dataset)
    assert report["corpus"].keys() == {
        "bm25.md",
        "dense_retrieval.md",
        "hybrid_retrieval.md",
        "rag.md",
        "reranking.md",
    }
    assert "Recording saved to" in capsys.readouterr().out


@pytest.mark.parametrize("corpus_kind", ["missing", "file", "empty", "blank"])
def test_unusable_corpus_reports_path_error(corpus_kind, monkeypatch, tmp_path, capsys):
    corpus = tmp_path / "corpus"
    if corpus_kind == "file":
        corpus.write_text("Not a directory.")
    elif corpus_kind in {"empty", "blank"}:
        corpus.mkdir()
        if corpus_kind == "blank":
            (corpus / "blank.md").write_text(" \n")
    monkeypatch.setattr(sys, "argv", ["retrieval", "--corpus", str(corpus)])

    with pytest.raises(SystemExit) as exc:
        retrieval.main()

    assert exc.value.code == 2
    error = capsys.readouterr().err
    assert str(corpus) in error
    assert "Invalid evidence annotation" not in error
    if corpus_kind in {"missing", "file"}:
        assert "must be an existing directory" in error
    else:
        assert "No non-empty Markdown or text documents" in error
