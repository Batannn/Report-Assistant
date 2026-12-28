"""One place for the language model settings, so every step uses the same provider and model."""
import os

from openai import OpenAI

DEFAULT_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_MODEL = "openai/gpt-oss-20b"


def get_client() -> OpenAI | None:
    """Client for the configured provider, or None without an API key."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return None
    # The SDK waits as long as the server asks between retries; free tiers need more than the default 2.
    return OpenAI(api_key=api_key, base_url=os.getenv("OPENAI_BASE_URL") or DEFAULT_BASE_URL, max_retries=4)


def get_model() -> str:
    return os.getenv("LLM_MODEL") or DEFAULT_MODEL
