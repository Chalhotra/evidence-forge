import re

from evidence_forge.schemas import Chunk, Document

SENTENCE_BOUNDARY = re.compile(r"[.!?](?=\s|$)")


def split_sentences(text: str) -> list[tuple[int, int]]:
    """Return sentence spans, including final text without punctuation."""
    spans: list[tuple[int, int]] = []
    start = 0

    for match in SENTENCE_BOUNDARY.finditer(text):
        end = match.end()
        spans.append((start, end))
        start = end

    if start < len(text):
        spans.append((start, len(text)))

    return spans


def chunk_document(document: Document) -> list[Chunk]:
    chunks: list[Chunk] = []
    text = document.text

    for start, end in split_sentences(text):
        while start < end and text[start].isspace():
            start += 1
        while end > start and text[end - 1].isspace():
            end -= 1
        if start == end:
            continue

        chunks.append(
            Chunk(
                chunk_id=f"{document.document_id}:{start}:{end}",
                document_id=document.document_id,
                source_path=document.source_path,
                text=text[start:end],
                start_char=start,
                end_char=end,
            )
        )

    return chunks
