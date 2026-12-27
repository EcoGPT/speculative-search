"""Client for an SLM served behind an OpenAI-compatible ``/v1/chat/completions`` endpoint.

Tested request shape: vLLM. ``continue_final_message`` is vLLM's switch for answer
prefill; servers without it can run with ``prefill=False`` (see docs/serving.md).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import httpx

from .contract import (
    PREFILL,
    SYSTEM,
    Interpretation,
    format_input,
    parse_output,
    search_probability,
    tokens_from_openai,
)


@dataclass(frozen=True)
class SLMResult:
    interpretation: Interpretation | None
    p_search: float | None
    ms: float
    raw: str
    #: The server gave no usable response, so ``raw`` says nothing about the model.
    failed: bool = False


class SLMClient:
    """Asks the SLM about one turn. Never raises for a slow or broken server."""

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        api_key: str | None = None,
        system: str = SYSTEM,
        prefill: bool = True,
        max_tokens: int = 96,
        timeout_s: float = 0.4,
        extra_body: Mapping[str, Any] | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.system = system
        self.prefill = prefill
        self.max_tokens = max_tokens
        self.timeout_s = timeout_s
        self.extra_body = dict(extra_body or {})
        headers = {"authorization": f"Bearer {api_key}"} if api_key else {}
        # One pooled HTTP/1.1 keep-alive client: a new TLS handshake per turn costs
        # more than the model does.
        self._client = client or httpx.AsyncClient(headers=headers)

    def request_body(
        self,
        user_message: str,
        *,
        history: Sequence[tuple[str, str]] = (),
        state: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        messages: list[dict[str, str]] = [
            {"role": "system", "content": self.system},
            {"role": "user", "content": format_input(user_message, history=history, state=state)},
        ]
        body: dict[str, Any] = {
            "model": self.model,
            "temperature": 0,
            "max_tokens": self.max_tokens,
            "logprobs": True,
            "top_logprobs": 5,
        }
        if self.prefill:
            messages.append({"role": "assistant", "content": PREFILL})
            body["continue_final_message"] = True
            body["add_generation_prompt"] = False
            body["chat_template_kwargs"] = {"enable_thinking": False}
        body["messages"] = messages
        body.update(self.extra_body)
        return body

    async def interpret(
        self,
        user_message: str,
        *,
        history: Sequence[tuple[str, str]] = (),
        state: Mapping[str, Any] | None = None,
    ) -> SLMResult:
        started = time.perf_counter()
        try:
            response = await self._client.post(
                f"{self.base_url}/chat/completions",
                json=self.request_body(user_message, history=history, state=state),
                timeout=self.timeout_s,
            )
            response.raise_for_status()
            choice = response.json()["choices"][0]
            raw = choice["message"]["content"] or ""
            tokens = tokens_from_openai(choice.get("logprobs"))
        except (httpx.HTTPError, KeyError, IndexError, ValueError):
            return SLMResult(None, None, _ms_since(started), "", failed=True)
        return SLMResult(
            interpretation=parse_output(raw, prefilled=self.prefill),
            p_search=search_probability(tokens, prefilled=self.prefill),
            ms=_ms_since(started),
            raw=raw,
        )

    async def aclose(self) -> None:
        await self._client.aclose()


def _ms_since(started: float) -> float:
    return (time.perf_counter() - started) * 1000
