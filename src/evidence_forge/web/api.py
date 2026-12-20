import asyncio
import logging
import os
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from math import ceil
from pathlib import Path
from threading import Lock
from time import monotonic, perf_counter
from typing import Literal, Self

from dotenv import load_dotenv
from fastapi import APIRouter, FastAPI, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from groq import Groq
from pydantic import Field, ValidationError, field_validator, model_validator
from starlette.requests import ClientDisconnect
from starlette.responses import FileResponse, Response

from evidence_forge.errors import NoSearchableTextError
from evidence_forge.ingestion import content_hash
from evidence_forge.llm import GroqLLMClient, LLMClient
from evidence_forge.reporting import aggregate_evidence, build_deterministic_report
from evidence_forge.research import run_research
from evidence_forge.schemas import Document, ResearchReport, StrictModel

logger = logging.getLogger(__name__)

MAX_QUESTION_CHARS = 500
MAX_FILES = 4
MAX_FILE_BYTES = 16 * 1024
MAX_CORPUS_BYTES = 48 * 1024
MAX_REQUEST_BYTES = 128 * 1024
MAX_RUNS_PER_HOUR = 12
RATE_WINDOW_SECONDS = 60 * 60
STATIC_DIR = Path(__file__).with_name("static")

RunIssue = Literal["provider_unavailable", "provider_rejected", "invalid_model_output"]
RUN_ISSUES: dict[str, RunIssue] = {
    "LLMUnavailableError": "provider_unavailable",
    "LLMRequestError": "provider_rejected",
    "LLMOutputError": "invalid_model_output",
    "InvalidResearchPlanError": "invalid_model_output",
}


class UploadedDocument(StrictModel):
    name: str = Field(max_length=120)
    text: str = Field(max_length=MAX_FILE_BYTES)

    @field_validator("name")
    @classmethod
    def validate_name(cls, name: str) -> str:
        if (
            any(character in name for character in "/\\:")
            or any(ord(character) < 32 or ord(character) == 127 for character in name)
            or Path(name).suffix.lower() not in {".txt", ".md"}
        ):
            raise ValueError("Use a plain .txt or .md file name.")
        name.encode("utf-8")
        return name

    @field_validator("text")
    @classmethod
    def validate_text(cls, text: str) -> str:
        if "\0" in text or len(text.encode("utf-8")) > MAX_FILE_BYTES:
            raise ValueError("Use UTF-8 text files of at most 16 KiB each.")
        return text


class ResearchSubmission(StrictModel):
    question: str = Field(max_length=MAX_QUESTION_CHARS)
    documents: list[UploadedDocument] = Field(min_length=1, max_length=MAX_FILES)

    @field_validator("question")
    @classmethod
    def validate_question(cls, question: str) -> str:
        question.encode("utf-8")
        return question.strip()

    @model_validator(mode="after")
    def validate_documents(self) -> Self:
        if len({document.name.casefold() for document in self.documents}) != len(
            self.documents
        ):
            raise ValueError("Use a different name for each file.")
        if sum(len(document.text.encode("utf-8")) for document in self.documents) > (
            MAX_CORPUS_BYTES
        ):
            raise ValueError("Keep the combined file size at 48 KiB or less.")
        return self

    def source_documents(self) -> list[Document]:
        return [
            Document(
                document_id=document.name,
                source_path=document.name,
                content_hash=content_hash(document.text),
                text=document.text,
            )
            for document in self.documents
        ]


class ResearchResponse(StrictModel):
    run_id: str
    report: ResearchReport
    issue: RunIssue | None
    model_calls: int
    elapsed_ms: float


class DemoLimit:
    def __init__(self) -> None:
        self._active = Lock()
        self._started: deque[float] = deque()

    def run(self, submission: ResearchSubmission, llm: LLMClient) -> ResearchResponse:
        if not self._active.acquire(blocking=False):
            raise HTTPException(
                429,
                "Another report is running. Try again shortly.",
                {"Retry-After": "10"},
            )
        try:
            now = monotonic()
            while self._started and now - self._started[0] >= RATE_WINDOW_SECONDS:
                self._started.popleft()
            if len(self._started) >= MAX_RUNS_PER_HOUR:
                retry_after = ceil(RATE_WINDOW_SECONDS - (now - self._started[0]))
                raise HTTPException(
                    429,
                    "The demo has reached its shared hourly limit. Try again later.",
                    {"Retry-After": str(retry_after)},
                )
            self._started.append(now)
            return build_research_response(submission, llm)
        finally:
            self._active.release()


async def read_submission(request: Request) -> ResearchSubmission:
    content_type = request.headers.get("content-type", "").partition(";")[0]
    if content_type.strip().lower() != "application/json":
        raise HTTPException(415, "Send the question and documents as JSON.")

    body = bytearray()
    try:
        async for block in request.stream():
            if len(body) + len(block) > MAX_REQUEST_BYTES:
                raise HTTPException(413, "The request is too large.")
            body.extend(block)
    except ClientDisconnect:
        raise HTTPException(400, "The upload ended early.") from None

    try:
        return ResearchSubmission.model_validate_json(body)
    except ValidationError:
        raise HTTPException(
            422,
            "Use a question of up to 500 characters and 1–4 nonempty UTF-8 text files. "
            "Use distinct .txt or .md names and keep files within the size limits.",
        ) from None


def build_research_response(
    submission: ResearchSubmission, llm: LLMClient
) -> ResearchResponse:
    start = perf_counter()
    try:
        state = run_research(submission.question, submission.source_documents(), llm)
    except NoSearchableTextError as exc:
        raise HTTPException(422, str(exc)) from None

    report = build_deterministic_report(aggregate_evidence(state), status=state.status)
    trace = state.run_trace
    issue = next(
        (
            RUN_ISSUES[event.reason]
            for event in trace.events
            if event.reason is not None and event.reason in RUN_ISSUES
        ),
        None,
    )
    elapsed_ms = round((perf_counter() - start) * 1000, 1)
    trace.wall_time_ms = elapsed_ms
    prompt_tokens = [event.prompt_tokens for event in trace.events if event.llm_call]
    completion_tokens = [
        event.completion_tokens for event in trace.events if event.llm_call
    ]
    logger.info(
        "research run_id=%s status=%s issue=%s claims=%s calls=%s elapsed_ms=%s "
        "known_prompt_tokens=%s missing_prompt_usage=%s "
        "known_completion_tokens=%s missing_completion_usage=%s",
        trace.run_id,
        report.status,
        issue,
        len(report.evidence),
        state.llm_calls,
        elapsed_ms,
        sum(value for value in prompt_tokens if value is not None),
        prompt_tokens.count(None),
        sum(value for value in completion_tokens if value is not None),
        completion_tokens.count(None),
    )
    return ResearchResponse(
        run_id=trace.run_id,
        report=report,
        issue=issue,
        model_calls=state.llm_calls,
        elapsed_ms=elapsed_ms,
    )


router = APIRouter()


@router.get("/", response_class=FileResponse)
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@router.get("/health")
async def health(request: Request) -> dict[str, str | bool]:
    return {"status": "ok", "research_available": request.app.state.llm is not None}


@router.post("/api/research")
async def research(request: Request) -> ResearchResponse:
    submission = await read_submission(request)
    llm = request.app.state.llm
    if llm is None:
        raise HTTPException(503, "Live research is unavailable. Try again later.")

    return await asyncio.to_thread(request.app.state.demo_limit.run, submission, llm)


def create_app(llm: LLMClient | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        logging.basicConfig(
            level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
        )
        if llm is not None:
            application.state.llm = llm
            yield
            return

        load_dotenv()
        api_key = os.environ.get("GROQ_API_KEY")
        model = os.environ.get("LLM_MODEL")
        if not api_key or not model:
            application.state.llm = None
            yield
            return

        with Groq(api_key=api_key, timeout=10.0, max_retries=1) as client:
            application.state.llm = GroqLLMClient(client=client, model=model)
            yield

    application = FastAPI(
        title="EvidenceForge",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        lifespan=lifespan,
    )
    application.state.demo_limit = DemoLimit()

    @application.middleware("http")
    async def protect_response(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        response = await call_next(request)
        response.headers["Content-Security-Policy"] = (
            "default-src 'none'; script-src 'self'; style-src 'self'; "
            "connect-src 'self'; img-src 'self'; frame-ancestors 'none'; "
            "base-uri 'none'; form-action 'self'"
        )
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    application.include_router(router)
    application.mount("/assets", StaticFiles(directory=STATIC_DIR), name="assets")
    return application


app = create_app()
