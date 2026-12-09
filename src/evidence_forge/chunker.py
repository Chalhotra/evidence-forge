from evidence_forge.schemas import Chunk, Document


def chunk_document(
    document: Document,
    *,
    chunk_size: int = 1000,
    overlap: int = 200,
) -> list[Chunk]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must be between 0 and chunk_size - 1")

    chunks: list[Chunk] = []
    text = document.text
    start = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))

        chunk = Chunk(
            chunk_id=f"{document.document_id}:{start}:{end}",
            document_id=document.document_id,
            source_path=document.source_path,
            text=text[start:end],
            start_char=start,
            end_char=end,
        )

        chunks.append(chunk)

        if end == len(text):
            break

        start = end - overlap

    return chunks
