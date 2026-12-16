"""Model client.

Generation runs on a vLLM server (OpenAI-compatible API). The base model is the
Indian-litigation model (general adapter merged in); task adapters are loaded
on the server with ``--lora-modules`` and picked per request by passing the
adapter's name as the model name.

``FakeLLM`` lets the whole product run in tests without a model.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Callable, Iterator, Protocol

Messages = list[dict[str, str]]

# Adapter names as registered on the server. None = the merged base model.
ADAPTERS: dict[str, str | None] = {"litigation": None, "arguments": "illa-arguments", "hearing": "illa-hearing"}


@dataclass
class Completion:
    text: str
    model: str
    first_token_s: float | None = None
    total_s: float | None = None


class LLMClient(Protocol):
    def complete(self, messages: Messages, adapter: str = "litigation", max_tokens: int = 1024,
                 temperature: float = 0.2) -> Completion: ...

    def stream(self, messages: Messages, adapter: str = "litigation", max_tokens: int = 1024,
               temperature: float = 0.2) -> Iterator[str]: ...


class OpenAICompatClient:
    def __init__(self, base_url: str, base_model: str, api_key: str = "EMPTY",
                 adapters: dict[str, str | None] | None = None, timeout: float = 300.0):
        import httpx

        self.base_model = base_model
        self.adapters = adapters or ADAPTERS
        self._http = httpx.Client(base_url=base_url.rstrip("/"), timeout=timeout,
                                  headers={"Authorization": f"Bearer {api_key}"})

    def _model(self, adapter: str) -> str:
        if adapter not in self.adapters:
            raise ValueError(f"unknown adapter {adapter!r}")
        return self.adapters[adapter] or self.base_model

    def _payload(self, messages: Messages, adapter: str, max_tokens: int, temperature: float, stream: bool) -> dict:
        return {"model": self._model(adapter), "messages": messages, "max_tokens": max_tokens,
                "temperature": temperature, "stream": stream}

    def complete(self, messages, adapter="litigation", max_tokens=1024, temperature=0.2) -> Completion:
        t0 = time.perf_counter()
        r = self._http.post("/chat/completions", json=self._payload(messages, adapter, max_tokens, temperature, False))
        r.raise_for_status()
        return Completion(text=r.json()["choices"][0]["message"]["content"], model=self._model(adapter),
                          total_s=time.perf_counter() - t0)

    def stream(self, messages, adapter="litigation", max_tokens=1024, temperature=0.2) -> Iterator[str]:
        payload = self._payload(messages, adapter, max_tokens, temperature, True)
        with self._http.stream("POST", "/chat/completions", json=payload) as r:
            r.raise_for_status()
            for line in r.iter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                delta = json.loads(data)["choices"][0].get("delta", {}).get("content")
                if delta:
                    yield delta


@dataclass
class FakeLLM:
    """Deterministic stand-in: ``responder(messages, adapter)`` returns the reply."""

    responder: Callable[[Messages, str], str] = lambda messages, adapter: "OK"
    calls: list[tuple[Messages, str]] = field(default_factory=list)

    def complete(self, messages, adapter="litigation", max_tokens=1024, temperature=0.2) -> Completion:
        self.calls.append((messages, adapter))
        return Completion(text=self.responder(messages, adapter), model=f"fake:{adapter}", total_s=0.0)

    def stream(self, messages, adapter="litigation", max_tokens=1024, temperature=0.2) -> Iterator[str]:
        text = self.complete(messages, adapter, max_tokens, temperature).text
        for i in range(0, len(text), 16):
            yield text[i:i + 16]
