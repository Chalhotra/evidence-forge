import hashlib
from pathlib import Path

from evidence_forge.schemas import Document


def content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_documents(root: Path) -> list[Document]:
    documents = []

    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue

        if path.suffix.lower() not in {".txt", ".md"}:
            continue

        text = path.read_bytes().decode("utf-8")

        if not text.strip():
            continue

        relative_path = path.relative_to(root).as_posix()

        document = Document(
            document_id=relative_path,
            source_path=relative_path,
            content_hash=content_hash(text=text),
            text=text,
        )

        documents.append(document)

    return documents
