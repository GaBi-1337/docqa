"""Thin client for any OpenAI-compatible chat endpoint."""
from __future__ import annotations

import json
import logging
import re

import openai
from openai import OpenAI

from .config import LLMSettings

log = logging.getLogger(__name__)


class LLMError(Exception):
    """The model could not be reached or returned something unusable."""


class LLMUnavailable(LLMError):
    """The endpoint is unreachable, refuses the key, or doesn't know the model."""


class LLM:
    def __init__(self, settings: LLMSettings, timeout: float = 180, max_tokens: int = 4096):
        if not settings.base_url:
            raise LLMUnavailable("LLM_BASE_URL is not set (see .env.example)")
        if not settings.model:
            raise LLMUnavailable("LLM_MODEL is not set (see .env.example)")
        self.s = settings
        self.max_tokens = max_tokens
        # The SDK retries connection errors, 429s and 5xx twice with exponential backoff.
        self.client = OpenAI(base_url=settings.base_url, api_key=settings.api_key, timeout=timeout, max_retries=2)
        self._json_mode = True
        self.last_usage: dict = {}          # token counts of the most recent call, for the eval

    def check(self) -> None:
        """Fail fast, before a long ingestion, if the endpoint is down or rejects the key."""
        try:
            self.client.with_options(max_retries=0, timeout=15).models.list()
        except openai.APIConnectionError as e:
            raise LLMUnavailable(f"cannot reach the model server at {self.s.base_url} (LLM_BASE_URL)") from e
        except openai.AuthenticationError as e:
            raise LLMUnavailable(f"the model server at {self.s.base_url} rejected the API key (LLM_API_KEY)") from e
        except openai.APIStatusError as e:
            log.info("models.list returned %s; assuming the endpoint is reachable", e.status_code)

    def chat(self, messages: list[dict], json_output: bool = False, max_tokens: int | None = None) -> str:
        limit = max_tokens or self.max_tokens
        kw: dict = {"model": self.s.model, "messages": messages, "temperature": 0, "max_tokens": limit}
        if self.s.reasoning_effort:
            kw["reasoning_effort"] = self.s.reasoning_effort
        if json_output and self._json_mode:
            kw["response_format"] = {"type": "json_object"}
        try:
            resp = self.client.chat.completions.create(**kw)
        except openai.BadRequestError as e:
            if json_output and self._json_mode and "response_format" in str(e).lower():
                log.info("endpoint rejects response_format; falling back to prompt-only JSON")
                self._json_mode = False
                return self.chat(messages, json_output, max_tokens)
            raise LLMError(f"the model rejected the request: {e.message}") from e
        except openai.NotFoundError as e:
            raise LLMUnavailable(f"model {self.s.model!r} not found at {self.s.base_url} (LLM_MODEL)") from e
        except openai.AuthenticationError as e:
            raise LLMUnavailable("the model server rejected the API key (LLM_API_KEY)") from e
        except (openai.APIConnectionError, openai.APITimeoutError) as e:
            raise LLMUnavailable(f"cannot reach the model server at {self.s.base_url}") from e
        except openai.APIStatusError as e:
            raise LLMError(f"the model server returned HTTP {e.status_code}") from e
        u = resp.usage
        self.last_usage = {"prompt_tokens": getattr(u, "prompt_tokens", None),
                           "completion_tokens": getattr(u, "completion_tokens", None)} if u else {}
        choice = resp.choices[0]
        content = choice.message.content or ""
        if choice.finish_reason == "length":
            raise LLMError(f"the reply was cut off at {limit} tokens")
        log.debug("LLM reply (%s tokens): %s", getattr(resp.usage, "completion_tokens", "?"), content)
        return content

    def chat_json(self, messages: list[dict], max_tokens: int | None = None) -> dict:
        text = self.chat(messages, json_output=True, max_tokens=max_tokens)
        data = parse_json(text)
        if data is None:
            raise LLMError(f"the reply was not valid JSON: {text[:200]!r}")
        return data


def parse_json(text: str) -> dict | None:
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.S)
        if not m:
            return None
        try:
            data = json.loads(m.group(0))
        except json.JSONDecodeError:
            return None
    return data if isinstance(data, dict) else None
