class LLMError(Exception):
    """Base exception for LLM-related failures."""


class LLMUnavailableError(LLMError):
    """The provider is temporarily unavailable."""


class LLMRequestError(LLMError):
    """The provider rejected the request."""


class LLMOutputError(LLMError):
    """The model returned an invalid response."""


class InvalidResearchPlanError(Exception):
    """The research plan violates application constraints."""


class NoSearchableTextError(ValueError):
    """The documents contain no searchable text."""
