from evals.metrics import evaluate_coverage, evaluate_plan
from evidence_forge.schemas import ResearchPlan, ResearchTask


def test_partial_coverage():
    plan = ResearchPlan(
        tasks=[
            ResearchTask(
                facet="Retrieval mechanism",
                question="How does BM25 work?",
                search_query="BM25 lexical ranking",
            )
        ]
    )

    aspects = {
        "lexical": ["bm25", "lexical"],
        "dense": ["embedding", "vector"],
    }

    result = evaluate_coverage(plan, aspects)

    assert result == {
        "lexical": True,
        "dense": False,
    }

    metrics = evaluate_plan(
        plan,
        aspects,
        max_tasks=5,
    )

    assert metrics["coverage"] == 0.5
    assert metrics["valid"] is True
