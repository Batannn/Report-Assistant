"""Failures the user can do something about, and what to tell them."""
import urllib.error

import arxiv
import openai
import requests

from src.research_assistant.llm import get_model


class ReportError(Exception):
    """A report cannot be made; the message says why and is shown to the user."""


def describe_error(exc: Exception) -> str | None:
    """What the user can do about an expected failure, or None if it is a bug."""
    if isinstance(exc, ReportError):
        return str(exc)
    if isinstance(exc, (openai.AuthenticationError, openai.PermissionDeniedError)):
        return "The API key was rejected. Check OPENAI_API_KEY and OPENAI_BASE_URL in .env."
    if isinstance(exc, openai.NotFoundError):
        return f"The model '{get_model()}' is not available. Check LLM_MODEL in .env."
    if isinstance(exc, openai.RateLimitError):
        return "The language model's rate limit was reached. Wait a minute or use fewer papers."
    if isinstance(exc, openai.APIConnectionError):
        return "Could not reach the language model. Check your connection and OPENAI_BASE_URL in .env."
    if isinstance(exc, openai.APIError):
        return f"The language model returned an error: {exc.message}"
    if isinstance(exc, (arxiv.ArxivError, requests.RequestException, urllib.error.URLError, TimeoutError)):
        return "Could not reach the paper databases. Try again in a minute."
    return None
