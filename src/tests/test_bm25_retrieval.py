import pytest

from evidence_forge.retriever import BM25Retriever
from evidence_forge.schemas import Chunk


def make_chunk(chunk_id: str, text: str) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        document_id=f"{chunk_id}.md",
        source_path=f"{chunk_id}.md",
        text=text,
        start_char=0,
        end_char=len(text),
    )


@pytest.fixture
def retriever():
    chunks = [
        make_chunk(
            "bm25",
            "BM25 ranks documents using term frequency "
            "and document length normalization.",
        ),
        make_chunk(
            "dense",
            "Dense retrieval uses vector embeddings "
            "to represent semantic meaning.",
        ),
        make_chunk(
            "rag",
            "Retrieval augmented generation supplies "
            "external context to language models.",
        ),
    ]

    return BM25Retriever(chunks)


def test_relevant_chunk_ranked_first(retriever):
    passages = retriever.search(
        query="BM25 term frequency",
        limit=3,
    )

    assert passages
    assert passages[0].source_id == "bm25"
    
def test_case_insensitive_search(retriever):
    upper = retriever.search("BM25", limit=3)
    lower = retriever.search("bm25", limit=3)

    assert upper
    assert upper == lower
    
def test_no_matching_terms_returns_empty(retriever):
    passages = retriever.search(
        query="astronomy",
        limit=3,
    )

    assert passages == []

def test_search_respects_limit(retriever):
    passages = retriever.search(
        query="bm25 dense generation",
        limit=1,
    )

    assert len(passages) == 1


def test_limit_larger_than_corpus(retriever):
    passages = retriever.search(
        query="bm25 dense generation",
        limit=100,
    )

    assert len(passages) == 3
    

@pytest.mark.parametrize(
    "query",
    ["", "   ", "!?"],
)
def test_empty_query_returns_empty(retriever, query):
    assert retriever.search(query, limit=3) == []
    
def test_empty_corpus_rejected():
    with pytest.raises(ValueError):
        BM25Retriever([])
        
def test_preserves_original_source_text():
    text = "BM25 uses Term Frequency.\n"

    retriever = BM25Retriever([
        make_chunk("source_1", text),
    ])

    passages = retriever.search("bm25", limit=1)

    assert len(passages) == 1
    assert passages[0].source_id == "source_1"
    assert passages[0].text == text