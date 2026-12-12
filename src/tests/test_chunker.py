import hashlib

import pytest

from evidence_forge.chunker import chunk_document, split_sentences
from evidence_forge.ingestion import content_hash
from evidence_forge.schemas import Document


@pytest.fixture
def document():
    text = "  BM25 ranks. \n RAG retrieves!\tDoes it work?  Final fragment  "
    return Document(
        document_id="test.md",
        source_path="test.md",
        content_hash=content_hash(text),
        text=text,
    )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("", []),
        ("No punctuation", [(0, 14)]),
        ("One. Two! Three?", [(0, 4), (4, 9), (9, 16)]),
        ("One.\nTail", [(0, 4), (4, 9)]),
        ("Value 0.75. Next.", [(0, 11), (11, 17)]),
        ("Wait... Really?!", [(0, 7), (7, 16)]),
        ("One.Two", [(0, 7)]),
    ],
)
def test_sentence_spans(text, expected):
    assert split_sentences(text) == expected


def test_chunks_contain_one_sentence_or_final_fragment(document):
    chunks = chunk_document(document)

    assert [chunk.text for chunk in chunks] == [
        "BM25 ranks.",
        "RAG retrieves!",
        "Does it work?",
        "Final fragment",
    ]


def test_chunks_preserve_source_attribution_and_offsets(document):
    chunks = chunk_document(document)

    for chunk in chunks:
        assert chunk.document_id == document.document_id
        assert chunk.source_path == document.source_path
        assert chunk.text == document.text[chunk.start_char : chunk.end_char]
        assert chunk.chunk_id == (
            f"{document.document_id}:{chunk.start_char}:{chunk.end_char}"
        )


def test_chunk_ids_are_deterministic_and_unique(document):
    first = chunk_document(document)
    second = chunk_document(document)

    first_ids = [chunk.chunk_id for chunk in first]
    assert first_ids == [chunk.chunk_id for chunk in second]
    assert len(set(first_ids)) == len(first_ids)


def test_trailing_whitespace_does_not_produce_chunk(document):
    document = document.model_copy(update={"text": "  One. \n\t "})

    chunks = chunk_document(document)

    assert len(chunks) == 1
    assert chunks[0].text == "One."
    assert (chunks[0].start_char, chunks[0].end_char) == (2, 6)
