import pytest
from pydantic import ValidationError

from evidence_forge.schemas import ResearchPlan


def test_valid_research_plan():
    raw = {
        "tasks": [
            {
                "facet": "Mechanism",
                "question": "How does BM25 work?",
                "search_query": "BM25 ranking algorithm",
            }
        ]
    }

    plan = ResearchPlan.model_validate(raw)

    assert len(plan.tasks) == 1
    assert plan.tasks[0].facet == "Mechanism"


def test_multiple_valid_tasks_accepted():
    raw = {
        "tasks": [
            {
                "facet": "Mechanism",
                "question": "How does BM25 work?",
                "search_query": "BM25 ranking algorithm",
            },
            {
                "facet": "Comparison",
                "question": "How does BM25 compare to TF-IDF?",
                "search_query": "BM25 versus TF-IDF",
            },
        ]
    }

    plan = ResearchPlan.model_validate(raw)

    assert len(plan.tasks) == 2
    assert [task.model_dump() for task in plan.tasks] == raw["tasks"]


def test_missing_search_query():
    raw = {
        "tasks": [
            {
                "facet": "Mechanism",
                "question": "How does BM25 work?",
            }
        ]
    }

    with pytest.raises(ValidationError):
        ResearchPlan.model_validate(raw)


@pytest.mark.parametrize("search_query", ["", " ", "  "])
def test_empty_search_query(search_query):
    raw = {
        "tasks": [
            {
                "facet": "Mechanism",
                "question": "How does BM25 work",
                "search_query": search_query,
            }
        ]
    }

    with pytest.raises(ValidationError, match="String must not be empty"):
        ResearchPlan.model_validate(raw)


@pytest.mark.parametrize("location", [(), ("tasks", 0)])
def test_unexpected_field(location):
    raw = {
        "tasks": [
            {
                "facet": "Mechanism",
                "question": "How does BM25 work?",
                "search_query": "BM25 ranking algorithm",
            }
        ]
    }
    target = raw
    for key in location:
        target = target[key]
    target["unexpected"] = "extra value"

    with pytest.raises(ValidationError) as exc_info:
        ResearchPlan.model_validate(raw)

    assert exc_info.value.errors()[0]["loc"] == (*location, "unexpected")
    assert exc_info.value.errors()[0]["type"] == "extra_forbidden"


@pytest.mark.parametrize(
    "tasks",
    [
        "BM25 ranking algorithm",
        '{"facet": "Mechanism", "question": "How does BM25 work?", '
        '"search_query": "BM25 ranking algorithm"}',
    ],
    ids=["plain_string", "json_task_string"],
)
def test_invalid_type_tasks(tasks):
    raw = {"tasks": tasks}

    with pytest.raises(ValidationError) as exc_info:
        ResearchPlan.model_validate(raw)

    assert exc_info.value.errors()[0]["loc"] == ("tasks",)
    assert exc_info.value.errors()[0]["type"] == "list_type"
