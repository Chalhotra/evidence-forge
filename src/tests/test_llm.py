from unittest.mock import Mock

import pytest

from evidence_forge.errors import LLMOutputError, LLMRequestError
from evidence_forge.llm import GroqLLMClient
from evidence_forge.schemas import ClaimResponse


def test_invalid_model_output():
    client = Mock()

    client.chat.completions.create.return_value = Mock(
        choices=[
            Mock(
                finish_reason="stop",
                message=Mock(content='{"unexpected": "value"}'),
            )
        ]
    )

    llm = GroqLLMClient(
        client=client,
        model="test-model",
    )

    with pytest.raises(LLMOutputError):
        llm.generate(
            messages=[],
            response_model=ClaimResponse,
        )


def test_truncated_model_output():
    client = Mock()

    client.chat.completions.create.return_value = Mock(
        choices=[
            Mock(
                finish_reason="length",
                message=Mock(content='{"claims": ['),
            )
        ]
    )

    llm = GroqLLMClient(
        client=client,
        model="test-model",
    )

    with pytest.raises(LLMOutputError):
        llm.generate(
            messages=[],
            response_model=ClaimResponse,
        )


import httpx
from groq import APIConnectionError, APIStatusError

from evidence_forge.errors import LLMUnavailableError


def test_connection_failure():
    client = Mock()

    client.chat.completions.create.side_effect = APIConnectionError(
        request=httpx.Request(
            "POST",
            "https://example.com",
        )
    )

    llm = GroqLLMClient(
        client=client,
        model="test-model",
    )

    with pytest.raises(LLMUnavailableError):
        llm.generate(
            messages=[],
            response_model=ClaimResponse,
        )


def test_empty_choices_list():
    client = Mock()
    client.chat.completions.create.return_value = Mock(choices=[])

    llm = GroqLLMClient(
        client=client,
        model="test-model",
    )

    with pytest.raises(LLMOutputError, match="Provider returned no choices"):
        llm.generate(messages=[], response_model=ClaimResponse)


def test_401_status_code():
    client = Mock()
    response = httpx.Response(
        status_code=401,
        request=httpx.Request("POST", "https://example.com"),
    )
    client.chat.completions.create.side_effect = APIStatusError(
        "Unauthorized", response=response, body={"error": "Invalid API key"}
    )

    llm = GroqLLMClient(
        client=client,
        model="test-model",
    )

    with pytest.raises(LLMRequestError, match="LLM request rejected: HTTP 401"):
        llm.generate(messages=[], response_model=ClaimResponse)


def test_429_status_code():
    client = Mock()
    response = httpx.Response(
        status_code=429,
        request=httpx.Request("POST", "https://example.com"),
    )
    client.chat.completions.create.side_effect = APIStatusError(
        "Too Many Requests",
        response=response,
        body={"error": "You have hit the rate limit"},
    )

    llm = GroqLLMClient(
        client=client,
        model="test-model",
    )

    with pytest.raises(
        LLMUnavailableError, match="LLM provider temporarily unavailable: HTTP 429"
    ):
        llm.generate(messages=[], response_model=ClaimResponse)
