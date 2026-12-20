import asyncio
from threading import Event
from unittest.mock import Mock

import pytest
from httpx import ASGITransport, AsyncClient

from evidence_forge.errors import LLMOutputError, LLMRequestError, LLMUnavailableError
from evidence_forge.llm import LLMResult
from evidence_forge.schemas import (
    Claim,
    ClaimResponse,
    ResearchPlan,
    ResearchTask,
    SupportResponse,
    SupportVerdict,
)
from evidence_forge.web import api as web

QUOTE = "The Cedar Library opens on Sundays."
SUBMISSION = {
    "question": "When does Cedar Library open?",
    "documents": [{"name": "notes.md", "text": f"\n{QUOTE}\r\n"}],
}
HOURS = ResearchTask(
    facet="Hours", question=SUBMISSION["question"], search_query="Cedar"
)
HOLIDAYS = ResearchTask(
    facet="Holidays",
    question="What are the library holiday hours?",
    search_query="Cedar holiday hours",
)
CLAIMS = ClaimResponse(
    claims=[
        Claim(statement=QUOTE, source_id=f"notes.md:1:{len(QUOTE) + 1}", quote=QUOTE)
    ]
)
VERDICTS = SupportResponse(
    verdicts=[SupportVerdict(claim_id=0, status="supported", reason="Exact support.")]
)


def post(llm, **kwargs):
    app = web.create_app(llm)

    async def send():
        async with (
            app.router.lifespan_context(app),
            AsyncClient(
                transport=ASGITransport(app=app), base_url="http://test"
            ) as client,
        ):
            return await client.post("/api/research", **kwargs)

    return asyncio.run(send())


def test_research_returns_verified_citations_through_api(fake_llm):
    llm = fake_llm([ResearchPlan(tasks=[HOURS]), CLAIMS, VERDICTS])

    response = post(llm, json=SUBMISSION)

    assert response.status_code == 200
    result = response.json()
    assert result["issue"] is None
    assert result["model_calls"] == len(llm.calls) == 3
    report = result["report"]
    assert report["status"] == "completed"
    assert report["sections"][0]["sentences"] == [
        {"text": QUOTE, "evidence_ids": ["E001"]}
    ]
    citation = report["evidence"]["E001"]["citation"]
    assert citation["source_path"] == "notes.md"
    assert citation["quote"] == QUOTE
    original = SUBMISSION["documents"][0]["text"]
    assert original[citation["start_char"] : citation["end_char"]] == QUOTE
    assert response.headers["Cache-Control"] == "no-store"
    assert "script-src 'self'" in response.headers["Content-Security-Policy"]


@pytest.mark.parametrize(
    ("name", "text"),
    [
        ("../notes.md", QUOTE),
        ("notes.csv", QUOTE),
        ("notes.txt", " "),
        ("notes.txt", "..."),
        ("notes.txt", "é" * (web.MAX_FILE_BYTES // 2 + 1)),
    ],
)
def test_invalid_uploads_never_call_the_model(name, text):
    llm = Mock()

    response = post(
        llm, json=SUBMISSION | {"documents": [{"name": name, "text": text}]}
    )

    assert response.status_code == 422
    llm.generate.assert_not_called()


def test_streaming_body_limit_never_calls_the_model():
    llm = Mock()

    async def stream():
        for _ in range(3):
            yield b"x" * (web.MAX_REQUEST_BYTES // 2)

    response = post(llm, content=stream(), headers={"content-type": "application/json"})

    assert response.status_code == 413
    llm.generate.assert_not_called()


def test_clean_abstention_returns_empty_section(fake_llm):
    llm = fake_llm([ResearchPlan(tasks=[HOURS]), ClaimResponse(claims=[])])

    result = post(llm, json=SUBMISSION).json()

    assert result["issue"] is None
    assert result["report"]["status"] == "completed"
    assert result["report"]["evidence"] == {}
    assert result["report"]["sections"][0]["sentences"] == []


def model_result(data):
    return LLMResult(
        data=data,
        model="fake-model",
        latency_ms=0.0,
        prompt_tokens=100,
        completion_tokens=30,
    )


def test_provider_error_preserves_verified_partial_results():
    llm = Mock()
    llm.generate.side_effect = [
        model_result(ResearchPlan(tasks=[HOURS, HOLIDAYS])),
        model_result(CLAIMS),
        model_result(VERDICTS),
        LLMUnavailableError("Private provider detail"),
    ]

    response = post(llm, json=SUBMISSION)

    result = response.json()
    assert result["issue"] == "provider_unavailable"
    assert result["report"]["status"] == "partial"
    assert list(result["report"]["evidence"]) == ["E001"]
    assert result["report"]["sections"][1]["sentences"] == []
    assert result["model_calls"] == 4
    assert "Private provider detail" not in response.text


@pytest.mark.parametrize(
    ("error", "issue"),
    [(LLMOutputError, "invalid_model_output"), (LLMRequestError, "provider_rejected")],
)
def test_failed_extraction_returns_a_safe_issue(error, issue):
    llm = Mock()
    llm.generate.side_effect = [
        model_result(ResearchPlan(tasks=[HOURS])),
        error("detail"),
    ]

    response = post(llm, json=SUBMISSION)

    result = response.json()
    assert result["issue"] == issue
    assert result["report"]["status"] == "failed"
    assert result["report"]["evidence"] == {}
    assert "detail" not in response.text


def test_shared_limit_rejects_a_second_request(monkeypatch, fake_llm):
    monkeypatch.setattr(web, "MAX_RUNS_PER_HOUR", 1)
    llm = fake_llm([ResearchPlan(tasks=[HOURS]), ClaimResponse(claims=[])])
    app = web.create_app(llm)

    async def send():
        async with (
            app.router.lifespan_context(app),
            AsyncClient(
                transport=ASGITransport(app=app), base_url="http://test"
            ) as client,
        ):
            assert (
                await client.post("/api/research", json=SUBMISSION)
            ).status_code == 200
            second = await client.post("/api/research", json=SUBMISSION)
            assert second.status_code == 429
            assert int(second.headers["Retry-After"]) > 0

    asyncio.run(send())
    assert len(llm.calls) == 2


def test_active_run_blocks_a_second_run(fake_llm):
    started = Event()
    finish = Event()
    fake = fake_llm([ResearchPlan(tasks=[HOURS]), ClaimResponse(claims=[])])
    llm = Mock()

    def wait_and_generate(messages, response_model):
        started.set()
        assert finish.wait(3)
        return fake.generate(messages, response_model)

    llm.generate.side_effect = wait_and_generate
    app = web.create_app(llm)

    async def send():
        async with (
            app.router.lifespan_context(app),
            AsyncClient(
                transport=ASGITransport(app=app), base_url="http://test"
            ) as client,
        ):
            first = asyncio.create_task(client.post("/api/research", json=SUBMISSION))
            try:
                assert await asyncio.to_thread(started.wait, 3)
                second = await client.post("/api/research", json=SUBMISSION)
                assert second.status_code == 429
                assert second.headers["Retry-After"] == "10"
                health = await client.get("/health")
                assert health.json() == {"status": "ok", "research_available": True}
            finally:
                finish.set()
            assert (await first).status_code == 200

    asyncio.run(send())
    assert len(fake.calls) == 2


def test_same_origin_web_files_are_available():
    app = web.create_app(Mock())

    async def check():
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            home = await client.get("/")
            script = await client.get("/assets/app.js")
            css = await client.get("/assets/app.css")
            assert home.status_code == script.status_code == css.status_code == 200
            assert 'id="research-form"' in home.text
            assert 'src="/assets/app.js"' in home.text
            assert 'fetch("/api/research"' in script.text

    asyncio.run(check())
