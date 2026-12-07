import json
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from evidence_forge.errors import LLMOutputError
from evidence_forge.generator import SubquestionsGenerator
from evidence_forge.llm import GroqLLMClient, LLMResult
from evidence_forge.prompts import RESEARCH_PLANNING_PROMPT
from evidence_forge.schemas import ResearchPlan, ResearchRequest

SUBQUESTIONS = [
    "How does BM25 score documents?",
    "How does vector search rank documents?",
    "How do their retrieval strengths compare?",
]


def test_research_plan_accepts_three_subquestions():
    plan = ResearchPlan(subquestions=SUBQUESTIONS)
    assert ResearchPlan.model_validate_json(plan.model_dump_json()) == plan


@pytest.mark.parametrize(
    "subquestions",
    [
        [],
        SUBQUESTIONS[:2],
        SUBQUESTIONS + ["Another question?"],
        ["", *SUBQUESTIONS[:2]],
        ["   ", *SUBQUESTIONS[:2]],
        [None, *SUBQUESTIONS[:2]],
        [123, *SUBQUESTIONS[:2]],
    ],
)
def test_research_plan_rejects_invalid_subquestions(subquestions):
    with pytest.raises(ValidationError):
        ResearchPlan(subquestions=subquestions)


@pytest.mark.parametrize("question", ["", "   ", None, 123])
def test_research_request_rejects_invalid_question(question):
    with pytest.raises(ValidationError):
        ResearchRequest(question=question)


@pytest.mark.parametrize(
    "model, data",
    [
        (ResearchRequest, {"question": "How does BM25 work?", "extra": True}),
        (ResearchPlan, {"subquestions": SUBQUESTIONS, "extra": True}),
    ],
)
def test_research_schemas_reject_extra_fields(model, data):
    with pytest.raises(ValidationError):
        model.model_validate(data)


def test_subquestions_generator_uses_research_prompt_and_schema():
    llm = Mock()
    expected = LLMResult(
        data=ResearchPlan(subquestions=SUBQUESTIONS),
        model="fake-model",
        latency_ms=0,
        prompt_tokens=10,
        completion_tokens=20,
    )
    llm.generate.return_value = expected
    request = ResearchRequest(question="How does BM25 compare with vector search?")

    result = SubquestionsGenerator(llm).generate(request)

    assert result is expected
    llm.generate.assert_called_once_with(
        messages=[
            {"role": "system", "content": RESEARCH_PLANNING_PROMPT},
            {"role": "user", "content": request.model_dump_json()},
        ],
        response_model=ResearchPlan,
    )


@pytest.mark.parametrize("subquestions", [SUBQUESTIONS, SUBQUESTIONS[:2]])
def test_research_generation_validates_llm_output(subquestions):
    client = Mock()
    response = client.chat.completions.create.return_value
    response.choices = [Mock(finish_reason="stop")]
    response.choices[0].message.content = json.dumps({"subquestions": subquestions})
    response.model = "fake-model"
    response.usage = None
    generator = SubquestionsGenerator(GroqLLMClient(client, "fake-model"))
    request = ResearchRequest(question="How does BM25 compare with vector search?")

    if len(subquestions) == 3:
        assert generator.generate(request).data.subquestions == SUBQUESTIONS
    else:
        with pytest.raises(LLMOutputError):
            generator.generate(request)


def test_main_calls_research_generator(monkeypatch, capsys):
    from evidence_forge import main as main_module

    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    monkeypatch.setenv("LLM_MODEL", "fake-model")
    monkeypatch.setattr(main_module, "load_dotenv", Mock())
    monkeypatch.setattr(main_module, "Groq", Mock())
    llm = Mock()
    monkeypatch.setattr(main_module, "GroqLLMClient", Mock(return_value=llm))
    claim_result = LLMResult(
        data=ResearchPlan(subquestions=SUBQUESTIONS),
        model="fake-model",
        latency_ms=0,
        prompt_tokens=10,
        completion_tokens=20,
    )
    monkeypatch.setattr(
        main_module,
        "ClaimGenerator",
        Mock(return_value=Mock(generate=Mock(return_value=claim_result))),
    )
    research_generator = Mock()
    research_generator.generate.return_value = claim_result
    factory = Mock(return_value=research_generator)
    monkeypatch.setattr(main_module, "SubquestionsGenerator", factory)

    main_module.main()

    factory.assert_called_once_with(llm)
    research_generator.generate.assert_called_once()
    assert isinstance(research_generator.generate.call_args.args[0], ResearchRequest)
    assert "Research plan for:" in capsys.readouterr().out
