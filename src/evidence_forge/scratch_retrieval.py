from pathlib import Path

from evidence_forge.retriever import BM25Retriever
from evidence_forge.chunker import chunk_document
from evidence_forge.ingestion import load_documents


documents = load_documents(Path("corpus/"))

chunks = [
    chunk
    for document in documents
    for chunk in chunk_document(document)
]

retriever = BM25Retriever(chunks)

queries = [
    "BM25 term frequency saturation",
    "dense retrieval embeddings",
    "hybrid retrieval",
    "quantum cryptographic algorithms",
]

for query in queries:
    print(f"\nQuery: {query}")

    for passage in retriever.search(query, limit=3):
        print(f"\nSource: {passage.source_id}")
        print(passage.text[:200])