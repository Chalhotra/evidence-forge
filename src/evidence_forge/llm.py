import logging
import time
from dataclasses import dataclass
from typing import Generic, Protocol, TypeVar

from groq import APIConnectionError, APIStatusError, Groq
from pydantic import BaseModel, ValidationError

from evidence_forge.config import MAX_COMPLETION_TOKENS_PER_LLM_CALL
from evidence_forge.errors import (
    LLMOutputError,
    LLMRequestError,
    LLMUnavailableError,
)

T = TypeVar("T", bound=BaseModel)


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LLMResult(Generic[T]):
    data: T
    model: str
    latency_ms: float
    prompt_tokens: int | None
    completion_tokens: int | None


class LLMClient(Protocol):
    def generate(
        self,
        messages: list[dict[str, str]],
        response_model: type[T],
    ) -> LLMResult[T]: ...


class GroqLLMClient:
    def __init__(self, client: Groq, model: str):
        self.client = client
        self.model = model

    def generate(
        self,
        messages: list[dict[str, str]],
        response_model: type[T],
    ) -> LLMResult[T]:

        start = time.perf_counter()

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=0.2,
                max_completion_tokens=MAX_COMPLETION_TOKENS_PER_LLM_CALL,
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": response_model.__name__,
                        "strict": True,
                        "schema": response_model.model_json_schema(),
                    },
                },
            )
        except APIConnectionError as exc:
            raise LLMUnavailableError("Unable to connect to the LLM provider.") from exc
        except APIStatusError as exc:
            status = exc.status_code

            if status in {408, 409, 429} or status >= 500:
                raise LLMUnavailableError(
                    f"LLM provider temporarily unavailable: HTTP {status}"
                ) from exc

            logger.log(level=1, msg=exc.message)
            raise LLMRequestError(f"LLM request rejected: HTTP {status}") from exc

        if not response.choices:
            raise LLMOutputError("Provider returned no choices.")

        choice = response.choices[0]

        if choice.finish_reason != "stop":
            raise LLMOutputError(f"Unexpected finish reason: {choice.finish_reason}")

        if not choice.message.content or not choice.message.content.strip():
            raise LLMOutputError("Model returned no content")

        try:
            data = response_model.model_validate_json(choice.message.content)
        except ValidationError as exc:
            raise LLMOutputError("Model response failed schema validation.") from exc

        latency_ms = (time.perf_counter() - start) * 1000
        usage = response.usage

        logger.info(
            "Generation completed | model=%s latency_ms=%.2f "
            "prompt_tokens=%s completion_tokens=%s",
            response.model,
            latency_ms,
            usage.prompt_tokens if usage else None,
            usage.completion_tokens if usage else None,
        )

        return LLMResult(
            data=data,
            model=response.model,
            latency_ms=latency_ms,
            prompt_tokens=usage.prompt_tokens if usage else None,
            completion_tokens=usage.completion_tokens if usage else None,
        )
