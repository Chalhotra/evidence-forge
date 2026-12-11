def precision_at_k(
    relevance: list[bool],
    k: int,
) -> float:
    if k <= 0:
        raise ValueError("k must be positive")

    return sum(relevance[:k]) / k


def recall_at_k(
    retrieved_relevant: int,
    total_relevant: int,
) -> float | None:
    if total_relevant == 0:
        return None

    return retrieved_relevant / total_relevant


def reciprocal_rank(
    relevance: list[bool],
) -> float:
    for rank, relevant in enumerate(relevance, start=1):
        if relevant:
            return 1.0 / rank

    return 0.0
