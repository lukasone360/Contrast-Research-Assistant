"""Model-agnostic LLM client adapters (OpenAI-compatible, Anthropic, Gemini, and offline Mock)."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class LLMResponse:
    content: str | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: dict[str, Any] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict)


class LLMClient(Protocol):
    model: str

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
    ) -> LLMResponse: ...


def _post_json(url: str, headers: dict[str, str], payload: dict[str, Any], timeout: int = 120) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json", **headers}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"LLM API HTTP {exc.code} from {url}: {body[:600]}") from exc


class OpenAICompatibleClient:
    """Works with OpenAI, OpenRouter, Groq, Together, vLLM, and local Ollama (/v1)."""

    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        base_url: str = "https://api.openai.com/v1",
        temperature: float = 0.0,
    ):
        self.model = model
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.temperature = temperature

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> LLMResponse:
        headers: dict[str, str] = {}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "tools": tools,
            "tool_choice": "auto",
            "temperature": self.temperature,
        }
        raw = _post_json(f"{self.base_url}/chat/completions", headers, payload)
        choice = raw["choices"][0]["message"]
        tool_calls: list[ToolCall] = []
        for idx, tc in enumerate(choice.get("tool_calls") or []):
            fn = tc.get("function", {})
            raw_args = fn.get("arguments")
            if isinstance(raw_args, str):
                args = json.loads(raw_args) if raw_args.strip() else {}
            elif isinstance(raw_args, dict):
                args = raw_args
            else:
                args = {}
            tool_calls.append(ToolCall(id=tc.get("id") or f"call_{idx}", name=fn["name"], arguments=args))

        return LLMResponse(
            content=choice.get("content"),
            tool_calls=tool_calls,
            usage=raw.get("usage", {}),
            raw=raw,
        )


class AnthropicClient:
    """Adapter for Anthropic Messages API (/v1/messages)."""

    def __init__(
        self,
        model: str,
        api_key: str,
        base_url: str = "https://api.anthropic.com/v1",
        max_tokens: int = 2048,
        temperature: float = 0.0,
    ):
        self.model = model
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.max_tokens = max_tokens
        self.temperature = temperature

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> LLMResponse:
        system_parts: list[str] = []
        anth_messages: list[dict[str, Any]] = []

        for msg in messages:
            role = msg["role"]
            if role == "system":
                system_parts.append(msg["content"])
            elif role == "user":
                anth_messages.append({"role": "user", "content": msg["content"]})
            elif role == "assistant":
                blocks: list[dict[str, Any]] = []
                if msg.get("content"):
                    blocks.append({"type": "text", "text": msg["content"]})
                for tc in msg.get("tool_calls") or []:
                    fn = tc["function"]
                    args = json.loads(fn["arguments"]) if isinstance(fn["arguments"], str) else fn["arguments"]
                    blocks.append({"type": "tool_use", "id": tc["id"], "name": fn["name"], "input": args})
                anth_messages.append({"role": "assistant", "content": blocks})
            elif role == "tool":
                block = {
                    "type": "tool_result",
                    "tool_use_id": msg["tool_call_id"],
                    "content": msg["content"],
                }
                if anth_messages and anth_messages[-1]["role"] == "user" and isinstance(anth_messages[-1]["content"], list):
                    anth_messages[-1]["content"].append(block)
                else:
                    anth_messages.append({"role": "user", "content": [block]})

        anth_tools = [
            {
                "name": t["function"]["name"],
                "description": t["function"]["description"],
                "input_schema": t["function"]["parameters"],
            }
            for t in tools
        ]

        payload: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "system": "\n\n".join(system_parts),
            "messages": anth_messages,
            "tools": anth_tools,
        }
        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
        }
        raw = _post_json(f"{self.base_url}/messages", headers, payload)

        text_chunks: list[str] = []
        tool_calls: list[ToolCall] = []
        for block in raw.get("content", []):
            if block.get("type") == "text":
                text_chunks.append(block.get("text", ""))
            elif block.get("type") == "tool_use":
                tool_calls.append(
                    ToolCall(id=block["id"], name=block["name"], arguments=block.get("input", {}))
                )

        return LLMResponse(
            content="\n".join(text_chunks).strip() or None,
            tool_calls=tool_calls,
            usage=raw.get("usage", {}),
            raw=raw,
        )


class GeminiClient:
    """Adapter for Google Gemini REST API (generativelanguage.googleapis.com)."""

    def __init__(
        self,
        model: str,
        api_key: str,
        base_url: str = "https://generativelanguage.googleapis.com/v1beta",
        temperature: float = 0.0,
    ):
        self.model = model
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.temperature = temperature

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> LLMResponse:
        system_parts: list[str] = []
        contents: list[dict[str, Any]] = []
        call_id_to_name: dict[str, str] = {}

        for msg in messages:
            role = msg["role"]
            if role == "system":
                system_parts.append(msg["content"])
            elif role == "user":
                contents.append({"role": "user", "parts": [{"text": msg["content"]}]})
            elif role == "assistant":
                parts: list[dict[str, Any]] = []
                if msg.get("content"):
                    parts.append({"text": msg["content"]})
                for tc in msg.get("tool_calls") or []:
                    fn = tc["function"]
                    call_id_to_name[tc["id"]] = fn["name"]
                    args = json.loads(fn["arguments"]) if isinstance(fn["arguments"], str) else fn["arguments"]
                    parts.append({"functionCall": {"name": fn["name"], "args": args}})
                contents.append({"role": "model", "parts": parts})
            elif role == "tool":
                fn_name = msg.get("name") or call_id_to_name.get(msg["tool_call_id"], "tool")
                resp_obj = json.loads(msg["content"]) if isinstance(msg["content"], str) else msg["content"]
                part = {"functionResponse": {"name": fn_name, "response": {"result": resp_obj}}}
                if contents and contents[-1]["role"] == "user" and "functionResponse" in contents[-1]["parts"][0]:
                    contents[-1]["parts"].append(part)
                else:
                    contents.append({"role": "user", "parts": [part]})

        func_decls = [
            {
                "name": t["function"]["name"],
                "description": t["function"]["description"],
                "parameters": {
                    k: v for k, v in t["function"]["parameters"].items() if k != "additionalProperties"
                },
            }
            for t in tools
        ]

        payload: dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": "\n\n".join(system_parts)}]},
            "contents": contents,
            "tools": [{"functionDeclarations": func_decls}],
            "generationConfig": {"temperature": self.temperature},
        }
        url = f"{self.base_url}/models/{self.model}:generateContent?key={self.api_key}"
        raw = _post_json(url, {}, payload)

        cand = raw["candidates"][0]["content"]
        text_chunks: list[str] = []
        tool_calls: list[ToolCall] = []
        for idx, part in enumerate(cand.get("parts", [])):
            if "text" in part and not part.get("thought"):
                text_chunks.append(part["text"])
            elif "functionCall" in part:
                fc = part["functionCall"]
                tool_calls.append(
                    ToolCall(
                        id=f"gemini_call_{idx}_{fc['name']}",
                        name=fc["name"],
                        arguments=fc.get("args", {}),
                    )
                )

        return LLMResponse(
            content="\n".join(text_chunks).strip() or None,
            tool_calls=tool_calls,
            usage=raw.get("usageMetadata", {}),
            raw=raw,
        )


class OllamaClient:
    """Native Ollama /api/chat client supporting configurable num_ctx (avoids 4k truncation on /v1)."""

    def __init__(
        self,
        model: str,
        base_url: str = "http://localhost:11434",
        temperature: float = 0.0,
        num_ctx: int = 16384,
        timeout: int = 120,
    ):
        self.model = model
        cleaned = base_url.rstrip("/")
        if cleaned.endswith("/v1"):
            cleaned = cleaned[:-3]
        self.base_url = cleaned
        self.temperature = temperature
        self.num_ctx = num_ctx
        self.timeout = timeout

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> LLMResponse:
        ollama_messages: list[dict[str, Any]] = []
        for msg in messages:
            role = msg["role"]
            if role in ("system", "user"):
                ollama_messages.append({"role": role, "content": msg.get("content") or ""})
            elif role == "assistant":
                m: dict[str, Any] = {"role": "assistant", "content": msg.get("content") or ""}
                if msg.get("tool_calls"):
                    converted_tcs: list[dict[str, Any]] = []
                    for tc in msg["tool_calls"]:
                        fn = tc["function"]
                        raw_args = fn.get("arguments")
                        if isinstance(raw_args, str):
                            args = json.loads(raw_args) if raw_args.strip() else {}
                        elif isinstance(raw_args, dict):
                            args = raw_args
                        else:
                            args = {}
                        converted_tcs.append(
                            {
                                "id": tc.get("id"),
                                "type": "function",
                                "function": {"name": fn["name"], "arguments": args},
                            }
                        )
                    m["tool_calls"] = converted_tcs
                ollama_messages.append(m)
            elif role == "tool":
                m = {"role": "tool", "content": msg.get("content") or ""}
                if msg.get("name"):
                    m["tool_name"] = msg["name"]
                ollama_messages.append(m)

        payload: dict[str, Any] = {
            "model": self.model,
            "stream": False,
            "messages": ollama_messages,
            "tools": tools,
            "options": {
                "temperature": self.temperature,
                "num_ctx": self.num_ctx,
            },
        }
        raw = _post_json(f"{self.base_url}/api/chat", {}, payload, timeout=self.timeout)
        choice = raw.get("message", {})
        tool_calls: list[ToolCall] = []
        for idx, tc in enumerate(choice.get("tool_calls") or []):
            fn = tc.get("function", {})
            raw_args = fn.get("arguments")
            if isinstance(raw_args, str):
                args = json.loads(raw_args) if raw_args.strip() else {}
            elif isinstance(raw_args, dict):
                args = raw_args
            else:
                args = {}
            tool_calls.append(
                ToolCall(id=tc.get("id") or f"ollama_call_{idx}", name=fn["name"], arguments=args)
            )

        usage: dict[str, Any] = {}
        if "prompt_eval_count" in raw:
            usage["prompt_tokens"] = raw["prompt_eval_count"]
        if "eval_count" in raw:
            usage["completion_tokens"] = raw["eval_count"]
        if usage:
            usage["total_tokens"] = usage.get("prompt_tokens", 0) + usage.get("completion_tokens", 0)

        return LLMResponse(
            content=(choice.get("content") or "").strip() or None,
            tool_calls=tool_calls,
            usage=usage,
            raw=raw,
        )


class MockLLMClient:
    """Deterministic scripted LLM client for offline testing without an API key."""

    def __init__(self, responses: list[LLMResponse], model: str = "mock-llm"):
        self.model = model
        self._responses = list(responses)
        self.received_messages: list[list[dict[str, Any]]] = []

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> LLMResponse:
        self.received_messages.append(json.loads(json.dumps(messages)))
        if not self._responses:
            raise RuntimeError("MockLLMClient ran out of scripted responses.")
        return self._responses.pop(0)


def create_client(
    provider: str,
    model: str | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
    temperature: float = 0.0,
) -> LLMClient:
    """Instantiate an LLM client from provider name and environment variables."""
    p = provider.strip().lower()

    if p == "openai":
        key = api_key or os.environ.get("OPENAI_API_KEY")
        if not key:
            raise ValueError("Missing OPENAI_API_KEY. Set it in your environment or pass api_key=...")
        return OpenAICompatibleClient(
            model=model or "gpt-5.4-mini",
            api_key=key,
            base_url=base_url or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
            temperature=temperature,
        )

    if p == "openrouter":
        key = api_key or os.environ.get("OPENROUTER_API_KEY")
        if not key:
            raise ValueError("Missing OPENROUTER_API_KEY.")
        return OpenAICompatibleClient(
            model=model or "openai/gpt-4o-mini",
            api_key=key,
            base_url=base_url or "https://openrouter.ai/api/v1",
            temperature=temperature,
        )

    if p == "ollama":
        num_ctx = int(os.environ.get("OLLAMA_NUM_CTX", "16384"))
        return OllamaClient(
            model=model or "ministral-3:8b",
            base_url=base_url or os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434"),
            temperature=temperature,
            num_ctx=num_ctx,
        )

    if p == "anthropic":
        key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise ValueError("Missing ANTHROPIC_API_KEY.")
        return AnthropicClient(
            model=model or "claude-sonnet-4-5",
            api_key=key,
            base_url=base_url or "https://api.anthropic.com/v1",
            temperature=temperature,
        )

    if p == "gemini":
        key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not key:
            raise ValueError("Missing GEMINI_API_KEY (or GOOGLE_API_KEY).")
        return GeminiClient(
            model=model or "gemini-2.5-flash",
            api_key=key,
            base_url=base_url or "https://generativelanguage.googleapis.com/v1beta",
            temperature=temperature,
        )

    raise ValueError(
        f"Unsupported provider {provider!r}. Choose from: openai, anthropic, gemini, openrouter, ollama."
    )
