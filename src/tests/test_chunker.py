import hashlib

import pytest

from evidence_forge.chunker import chunk_document
from evidence_forge.schemas import Document


@pytest.fixture
def document():
    text = "abcdefghijklmnopqrstuvwxyz"

    return Document(
        document_id="test.md",
        source_path="test.md",
        content_hash=hashlib.sha256(text.encode("utf-8")).hexdigest(),
        text=text,
    )


def test_small_document_produces_single_chunk(document):
    chunks = chunk_document(
        document,
        chunk_size=100,
        overlap=10,
    )

    assert len(chunks) == 1
    assert chunks[0].text == document.text


def test_chunks_preserve_source_attribution(document):
    chunks = chunk_document(
        document,
        chunk_size=10,
        overlap=3,
    )

    for chunk in chunks:
        assert chunk.document_id == document.document_id
        assert chunk.source_path == document.source_path

        assert chunk.text == document.text[chunk.start_char : chunk.end_char]


def test_chunk_ids_are_deterministic_and_unique(document):
    first = chunk_document(
        document,
        chunk_size=10,
        overlap=3,
    )

    second = chunk_document(
        document,
        chunk_size=10,
        overlap=3,
    )

    first_ids = [chunk.chunk_id for chunk in first]
    second_ids = [chunk.chunk_id for chunk in second]

    assert first_ids == second_ids
    assert len(set(first_ids)) == len(first_ids)


@pytest.mark.parametrize(
    ("chunk_size", "overlap"),
    [
        (0, 0),
        (-1, 0),
        (10, -1),
        (10, 10),
        (10, 11),
    ],
)
def test_invalid_chunk_configuration(
    document,
    chunk_size,
    overlap,
):
    with pytest.raises(ValueError):
        chunk_document(
            document,
            chunk_size=chunk_size,
            overlap=overlap,
        )


def test_no_redundant_trailing_chunk(document):
    chunks = chunk_document(
        document,
        chunk_size=10,
        overlap=2,
    )

    assert len(chunks) == 3
    assert chunks[-1].end_char == len(document.text)
