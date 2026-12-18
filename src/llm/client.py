# src/llm/client.py
"""
Thin wrapper around an OpenAI-compatible chat endpoint.
Provider, model, and key come from environment variables, so switching
providers means changing config, not code.

Quick test:
    python -m src.llm.client
"""

import os
import time
from dotenv import load_dotenv

import openai
from openai import OpenAI

load_dotenv(override=True)

# Defaults point at Gemini's OpenAI-compatible endpoint. Confirm the current
# base URL and free-tier model name in the provider's docs.
BASE_URL = os.environ.get("LLM_BASE_URL", "http://localhost:11434/v1")
MODEL = os.environ.get("LLM_MODEL", "qwen3:8b")
API_KEY_ENV_VAR = "LLM_API_KEY"
REASONING_EFFORT = os.environ.get("REASONING_EFFORT")  # None if unset

TEMPERATURE = 0.1
MAX_TOKENS = 4000
MAX_RETRIES = 3
RETRY_SLEEP_SECONDS = 5

# Errors worth retrying. Anything else (bad key, bad model name, bad request)
# fails immediately.
RETRYABLE_ERRORS = (
    openai.RateLimitError,
    openai.APITimeoutError,
    openai.APIConnectionError,
    openai.InternalServerError,
)

def get_client() -> OpenAI:
    """Build the client pointed at BASE_URL. The key comes from the
    environment only; there is no hardcoded fallback."""
    api_key = os.environ.get(API_KEY_ENV_VAR)
    if not api_key:
        raise RuntimeError(
            f"Environment variable {API_KEY_ENV_VAR} is not set. "
            f'In PowerShell: $env:{API_KEY_ENV_VAR} = "your-key"'
        )
    return OpenAI(api_key=api_key, base_url=BASE_URL, max_retries=0, timeout=120)


def call_llm(system: str, user: str, model: str = MODEL,
             temperature: float = TEMPERATURE) -> str:
    """Send one system + user message pair and return the reply text."""
    client = get_client()
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]

    last_error = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=MAX_TOKENS,
                extra_body={"reasoning_effort": REASONING_EFFORT} if REASONING_EFFORT else None
            )
            text = response.choices[0].message.content
            if not text or not text.strip():
                finish = response.choices[0].finish_reason
                raise RuntimeError(f"Empty reply from model (finish_reason={finish})")
            return text
        except RETRYABLE_ERRORS as e:
            last_error = e
            print(f"  Attempt {attempt}/{MAX_RETRIES} failed: {type(e).__name__}: {e}")
            if attempt < MAX_RETRIES:
                time.sleep(RETRY_SLEEP_SECONDS)

    raise RuntimeError(f"LLM call failed after {MAX_RETRIES} attempts") from last_error


def describe_config() -> dict:
    """Config for logging in output files. Never includes the key."""
    return {"base_url": BASE_URL, "model": MODEL, "temperature": TEMPERATURE}


if __name__ == "__main__":
    print(describe_config())
    print(call_llm("You are a helpful assistant.", "Say hello in five words."))