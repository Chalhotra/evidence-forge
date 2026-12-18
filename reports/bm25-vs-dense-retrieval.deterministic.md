# Compare BM25 and dense retrieval.

**Research status:** partial

## Mechanism

- BM25 is a sparse lexical ranking function used to estimate the relevance of a document to a query. [E001]
- Dense retrieval represents queries and documents as numerical vectors called embeddings. [E002]

## Effectiveness

- BM25-only, dense-only, and hybrid retrieval are compared on identical relevance judgments. [E003]

## Computational Efficiency

- BM25 does not require an embedding model or a vector index, unlike dense retrieval. [E004]

## Application Suitability

*Insufficient verified evidence.*

## Evidence

### E001

**Source:** `bm25.md`
**Character offsets:** 43:141

> BM25 is a sparse lexical ranking function used to estimate the relevance of a document to a query.

### E002

**Source:** `dense_retrieval.md`
**Character offsets:** 52:140

> Dense retrieval represents queries and documents as numerical vectors called embeddings.

### E003

**Source:** `hybrid_retrieval.md`
**Character offsets:** 2301:2386

> Compare BM25-only, dense-only, and hybrid retrieval on identical relevance judgments.

### E004

**Source:** `bm25.md`
**Character offsets:** 212:304

> Unlike dense retrieval, standard BM25 does not require an embedding model or a vector index.
