"""One interface, three providers.

``get_llm()`` picks a provider from the environment:

===========================  ============================================
Environment                  Result
===========================  ============================================
``AI_PROVIDER=openai``       :class:`OpenAIChat` (needs ``OPENAI_API_KEY``)
``AI_PROVIDER=anthropic``    :class:`AnthropicChat` (needs ``ANTHROPIC_API_KEY``)
``AI_PROVIDER=mock``         :class:`MockChat`
nothing set, no key present  :class:`MockChat`, so every template runs
===========================  ============================================

Only the standard library is used: the provider calls are plain ``urllib``
requests, so there is no SDK to install, pin or break.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence

DEFAULT_MODELS = {
    "openai": "gpt-4o-mini",
    "anthropic": "claude-3-5-sonnet-latest",
}
TIMEOUT_SECONDS = 60


class LLMError(RuntimeError):
    """A provider call failed, or a provider is misconfigured."""


@dataclass(frozen=True)
class Message:
    """One turn in a conversation."""

    role: str  # system | user | assistant
    content: str

    def as_dict(self) -> Dict[str, str]:
        return {"role": self.role, "content": self.content}


def _post_json(url: str, payload: Mapping, headers: Mapping[str, str]) -> dict:
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(url, data=body, method="POST")
    request.add_header("Content-Type", "application/json")
    for key, value in headers.items():
        request.add_header(key, value)
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:  # a real API error, show the body
        detail = exc.read().decode("utf-8", "replace")[:500]
        raise LLMError(f"{url} returned HTTP {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise LLMError(f"could not reach {url}: {exc.reason}") from exc


class LLM:
    """The whole contract: send messages, get text back."""

    name = "base"
    is_mock = False

    def complete(
        self,
        messages: Sequence[Message],
        *,
        temperature: float = 0.2,
        max_tokens: int = 800,
    ) -> str:
        raise NotImplementedError

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"<{type(self).__name__} name={self.name!r}>"


class MockChat(LLM):
    """Deterministic offline stand-in used for demos, tests and CI.

    It never calls the network, so every template can be run and reviewed
    before anyone adds a key.
    """

    name = "mock"
    is_mock = True

    def complete(
        self,
        messages: Sequence[Message],
        *,
        temperature: float = 0.2,
        max_tokens: int = 800,
    ) -> str:
        question = ""
        for message in reversed(list(messages)):
            if message.role == "user":
                question = message.content.strip()
                break
        last_line = question.splitlines()[-1].strip() if question else "(empty prompt)"
        if len(last_line) > 160:
            last_line = last_line[:157] + "..."
        return (
            "Demo mode: no model is configured, so this is a canned answer.\n"
            f"You asked: {last_line}\n"
            "Set AI_PROVIDER and the matching API key to get a real answer."
        )


class OpenAIChat(LLM):
    """Chat Completions API. Works with any OpenAI-compatible base URL."""

    name = "openai"

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
    ) -> None:
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        if not self.api_key:
            raise LLMError("AI_PROVIDER=openai but OPENAI_API_KEY is empty")
        self.model = model or os.environ.get("OPENAI_MODEL") or DEFAULT_MODELS["openai"]
        self.base_url = (
            base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1"
        ).rstrip("/")

    def complete(
        self,
        messages: Sequence[Message],
        *,
        temperature: float = 0.2,
        max_tokens: int = 800,
    ) -> str:
        payload = {
            "model": self.model,
            "messages": [m.as_dict() for m in messages],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        data = _post_json(
            f"{self.base_url}/chat/completions",
            payload,
            {"Authorization": f"Bearer {self.api_key}"},
        )
        try:
            return data["choices"][0]["message"]["content"].strip()
        except (KeyError, IndexError, AttributeError) as exc:
            raise LLMError(f"unexpected OpenAI response: {str(data)[:300]}") from exc


class AnthropicChat(LLM):
    """Messages API. System prompts travel in their own field."""

    name = "anthropic"

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
    ) -> None:
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        if not self.api_key:
            raise LLMError("AI_PROVIDER=anthropic but ANTHROPIC_API_KEY is empty")
        self.model = model or os.environ.get("ANTHROPIC_MODEL") or DEFAULT_MODELS["anthropic"]
        self.base_url = (
            base_url or os.environ.get("ANTHROPIC_BASE_URL") or "https://api.anthropic.com/v1"
        ).rstrip("/")

    def complete(
        self,
        messages: Sequence[Message],
        *,
        temperature: float = 0.2,
        max_tokens: int = 800,
    ) -> str:
        system = "\n\n".join(m.content for m in messages if m.role == "system").strip()
        turns = [m.as_dict() for m in messages if m.role != "system"]
        payload: Dict[str, object] = {
            "model": self.model,
            "messages": turns,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if system:
            payload["system"] = system
        data = _post_json(
            f"{self.base_url}/messages",
            payload,
            {
                "x-api-key": self.api_key,
                "anthropic-version": os.environ.get("ANTHROPIC_VERSION", "2023-06-01"),
            },
        )
        try:
            blocks = [b.get("text", "") for b in data["content"] if b.get("type") == "text"]
            return "\n".join(blocks).strip()
        except (KeyError, TypeError) as exc:
            raise LLMError(f"unexpected Anthropic response: {str(data)[:300]}") from exc


PROVIDERS = {"openai": OpenAIChat, "anthropic": AnthropicChat, "mock": MockChat}


def get_llm(provider: Optional[str] = None, model: Optional[str] = None) -> LLM:
    """Return a ready provider, falling back to the offline mock.

    Order: explicit argument, then ``AI_PROVIDER``, then whichever key is
    present, then the mock.
    """
    choice = (provider or os.environ.get("AI_PROVIDER") or "").strip().lower()
    if not choice:
        if os.environ.get("OPENAI_API_KEY"):
            choice = "openai"
        elif os.environ.get("ANTHROPIC_API_KEY"):
            choice = "anthropic"
        else:
            choice = "mock"
    if choice in ("mock", "demo", "offline"):
        return MockChat()
    factory = PROVIDERS.get(choice)
    if factory is None:
        raise LLMError(
            f"unknown provider {choice!r}; set AI_PROVIDER to one of: "
            + ", ".join(sorted(PROVIDERS))
        )
    if factory is MockChat:
        return MockChat()
    return factory(model=model)  # type: ignore[call-arg]
