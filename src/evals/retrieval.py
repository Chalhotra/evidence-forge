from time import perf_counter

from evals.retrieval_metrics import (
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from evidence_forge.retriever import Retriever
from evidence_forge.schemas import Chunk


def evaluate_query(
    retriever: Retriever,
    chunks_by_id: dict[str, Chunk],
    case: dict,
    k: int,
) -> dict:
    start = perf_counter()

    passages = retriever.search(
        query=case["query"],
        limit=k,
    )[:k]

    latency_ms = (perf_counter() - start) * 1000

    expected = {
        (item["source_path"], item["text"])
        for item in case["expected_evidence"]
    }

    found: set[tuple[str, str]] = set()
    relevance: list[bool] = []

    for passage in passages:
        chunk = chunks_by_id[passage.source_id]

        matches = {
            (source_path, text)
            for source_path, text in expected
            if chunk.source_path == source_path
            and text in chunk.text
        }

        relevance.append(bool(matches))
        found.update(matches)

    return {
        "id": case["id"],
        "query": case["query"],
        "answerable": bool(expected),
        "retrieved_ids": [
            passage.source_id
            for passage in passages
        ],
        "precision": precision_at_k(relevance, k),
        "recall": recall_at_k(len(found), len(expected)),
        "reciprocal_rank": reciprocal_rank(relevance),
        "latency_ms": latency_ms,
        "abstained": not passages,
    }
    
    
from statistics import mean


def summarize_retrieval(results: list[dict]) -> dict:
    if not results:
        raise ValueError("Evaluation dataset is empty")

    answerable = [
        row for row in results
        if row["answerable"]
    ]

    unanswerable = [
        row for row in results
        if not row["answerable"]
    ]

    return {
        "total_cases": len(results),
        "answerable_cases": len(answerable),
        "unanswerable_cases": len(unanswerable),
        "mean_precision": (
            mean(row["precision"] for row in answerable)
            if answerable else None
        ),
        "mean_recall": (
            mean(row["recall"] for row in answerable)
            if answerable else None
        ),
        "mrr": (
            mean(row["reciprocal_rank"] for row in answerable)
            if answerable else None
        ),
        "abstention_accuracy": (
            mean(row["abstained"] for row in unanswerable)
            if unanswerable else None
        ),
        "mean_latency_ms": mean(
            row["latency_ms"] for row in results
        ),
    }
    
import argparse
import json
from pathlib import Path

from evals.run import save_recording
from evidence_forge.retriever import BM25Retriever
from evidence_forge.chunker import chunk_document
from evidence_forge.ingestion import load_documents


DATASET_PATH = Path(__file__).with_name(
    "retrieval_dataset.json"
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--corpus",
        type=Path,
        default=Path("corpus"),
    )
    parser.add_argument("--k", type=int, default=3)
    args = parser.parse_args()

    if args.k <= 0:
        parser.error("--k must be positive")

    if not args.corpus.is_dir():
        parser.error(f"--corpus must be an existing directory: {args.corpus}")

    dataset = json.loads(
        DATASET_PATH.read_text(encoding="utf-8")
    )

    documents = load_documents(args.corpus)

    if not documents:
        parser.error(
            f"No non-empty Markdown or text documents found in corpus: {args.corpus}"
        )

    chunks = [
        chunk
        for document in documents
        for chunk in chunk_document(document)
    ] 

    chunks_by_id = {
        chunk.chunk_id: chunk
        for chunk in chunks
    }

    documents_by_path = {
        document.source_path: document
        for document in documents
    }

    for case in dataset:
        for evidence in case["expected_evidence"]:
            document = documents_by_path.get(
                evidence["source_path"]
            )

            if (
                document is None
                or not evidence["text"].strip()
                or evidence["text"] not in document.text
            ):
                raise ValueError(
                    f"Invalid evidence annotation: {case['id']}"
                )

    retriever = BM25Retriever(chunks)

    results = [
        evaluate_query(
            retriever,
            chunks_by_id,
            case,
            args.k,
        )
        for case in dataset
    ]

    report = {
        "retriever": "bm25",
        "chunking": "sentence",
        "k": args.k,
        "corpus": {
            doc.source_path: doc.content_hash
            for doc in documents
        },
        "dataset": dataset,
        "summary": summarize_retrieval(results),
        "cases": results,
    }

    output_dir = (
        Path(__file__).parent / "retrieval_results"
    )

    recording_path = save_recording(report, output_dir)

    print(json.dumps(report["summary"], indent=2))
    print(f"Recording saved to {recording_path}")


if __name__ == "__main__":
    main()
