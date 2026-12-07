from dataclasses import dataclass
import time
from typing import Generic, Protocol, TypeVar

from groq import Groq
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)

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
    ) -> LLMResult[T]:
        ...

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

        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0.2,
            max_completion_tokens=1024,
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": response_model.__name__,
                    "strict": True,
                    "schema": response_model.model_json_schema(),
                }
            }
        )

        latency_ms = (time.perf_counter() - start) * 1000

        choice = response.choices[0]

        if choice.finish_reason != "stop":
            raise RuntimeError(
                f"Incomplete response: {choice.finish_reason}"
            )

        if choice.message.content is None:
            raise RuntimeError("Model returned no content")

        data = response_model.model_validate_json(
            choice.message.content
        )

        usage = response.usage

        return LLMResult(
            data=data,
            model=response.model,
            latency_ms=latency_ms,
            prompt_tokens=usage.prompt_tokens if usage else None,
            completion_tokens=usage.completion_tokens if usage else None,
        )
