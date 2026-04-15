import os

import anthropic
from dotenv import load_dotenv

load_dotenv()


def get_client() -> anthropic.Anthropic:
    """
    Build an Anthropic client from environment variables.

    Prefers the unified/enterprise endpoint when both
    UNIFIED_ENDPOINT_BASE_URL_ANTHROPIC and UNIFIED_ENDPOINT_KEY are set.
    Falls back to a plain ANTHROPIC_API_KEY for local / direct use.
    """
    base_url = os.getenv("UNIFIED_ENDPOINT_BASE_URL_ANTHROPIC")
    api_key = os.getenv("UNIFIED_ENDPOINT_KEY") or os.getenv("ANTHROPIC_API_KEY")

    if not api_key:
        raise EnvironmentError(
            "No API key found. Set UNIFIED_ENDPOINT_KEY or ANTHROPIC_API_KEY in .env"
        )

    kwargs: dict = {"api_key": api_key}
    if base_url:
        kwargs["base_url"] = base_url

    return anthropic.Anthropic(**kwargs)
