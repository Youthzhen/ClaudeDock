"""Anthropic Messages API provider with raw SSE streaming over httpx."""

from __future__ import annotations

import asyncio
import json
from typing import Any, AsyncIterator

import httpx

from ..config import ProviderConfig
from ..models import (
    LLMEvent,
    Message,
    StreamDone,
    TextBlock,
    TextDelta,
    ToolCallArgsDelta,
    ToolCallReady,
    ToolCallStarted,
    ToolSpec,
    ToolUseBlock,
    Usage,
)
from .base import BaseLLMProvider, LLMError


class _RetryableError(Exception):
    pass


def _message_to_api(message: Message) -> dict[str, Any]:
    blocks: list[dict[str, Any]] = []
    for block in message.content:
        if block.type == "text":
            if block.text:
                blocks.append({"type": "text", "text": block.text})
        elif block.type == "tool_use":
            blocks.append(
                {
                    "type": "tool_use",
                    "id": block.id,
                    "name": block.name,
                    "input": block.input,
                }
            )
        elif block.type == "tool_result":
            item: dict[str, Any] = {
                "type": "tool_result",
                "tool_use_id": block.tool_use_id,
                "content": block.content,
            }
            if block.is_error:
                item["is_error"] = True
            blocks.append(item)
    return {"role": message.role, "content": blocks}


class AnthropicProvider(BaseLLMProvider):
    name = "anthropic"

    def __init__(
        self,
        config: ProviderConfig | None = None,
        *,
        client: httpx.AsyncClient | None = None,
        max_tokens: int = 8_192,
    ):
        self.config = config or ProviderConfig.from_env()
        self.model = self.config.model
        self.max_tokens = max_tokens
        self._client = client
        self._owns_client = client is None

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=httpx.Timeout(self.config.timeout))
            self._owns_client = True
        return self._client

    async def aclose(self) -> None:
        if self._client is not None and self._owns_client:
            await self._client.aclose()
            self._client = None

    async def stream(
        self,
        *,
        system: str,
        messages: list[Message],
        tools: list[ToolSpec],
    ) -> AsyncIterator[LLMEvent]:
        payload: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "stream": True,
            "messages": [_message_to_api(m) for m in messages],
        }
        if system:
            payload["system"] = [
                {
                    "type": "text",
                    "text": system,
                    "cache_control": {"type": "ephemeral"},
                }
            ]
        if tools:
            payload["tools"] = [t.anthropic_schema() for t in tools]

        attempt = 0
        while True:
            emitted = False
            try:
                async for ev in self._stream_once(payload):
                    emitted = True
                    yield ev
                return
            except (_RetryableError, httpx.TransportError) as exc:
                if emitted or attempt >= self.config.max_retries:
                    raise LLMError(f"Anthropic request failed: {exc}") from exc
                attempt += 1
                await asyncio.sleep(min(0.5 * (2**attempt), 8.0))

    async def _stream_once(self, payload: dict[str, Any]) -> AsyncIterator[LLMEvent]:
        if not self.config.api_key:
            raise LLMError(
                "ANTHROPIC_API_KEY is not set. Use --provider fake for offline demos."
            )
        client = self._get_client()
        headers = {
            "x-api-key": self.config.api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
            "accept": "text/event-stream",
        }
        url = self.config.base_url.rstrip("/") + "/v1/messages"

        usage = Usage()
        blocks: dict[int, dict[str, Any]] = {}
        stop_reason: str | None = None
        saw_done = False

        try:
            async with client.stream("POST", url, headers=headers, json=payload) as resp:
                if resp.status_code >= 400:
                    body = (await resp.aread()).decode("utf-8", errors="replace")
                    if resp.status_code in (408, 409, 429) or resp.status_code >= 500:
                        raise _RetryableError(f"HTTP {resp.status_code}: {body[:500]}")
                    raise LLMError(f"Anthropic HTTP {resp.status_code}: {body[:1000]}")

                async for line in resp.aiter_lines():
                    if not line or line.startswith(":"):
                        continue
                    if line.startswith("event:"):
                        continue
                    if not line.startswith("data:"):
                        continue
                    raw = line[5:].strip()
                    if not raw:
                        continue
                    try:
                        data = json.loads(raw)
                    except json.JSONDecodeError:
                        continue
                    event_type = data.get("type")

                    if event_type == "message_start":
                        msg = data.get("message", {})
                        u = msg.get("usage", {})
                        usage = Usage(
                            input_tokens=int(u.get("input_tokens", 0)),
                            output_tokens=int(u.get("output_tokens", 0)),
                            cache_read_input_tokens=int(u.get("cache_read_input_tokens", 0) or 0),
                            cache_creation_input_tokens=int(
                                u.get("cache_creation_input_tokens", 0) or 0
                            ),
                        )
                    elif event_type == "content_block_start":
                        index = int(data["index"])
                        cb = data.get("content_block", {})
                        if cb.get("type") == "text":
                            blocks[index] = {
                                "type": "text",
                                "parts": [cb.get("text", "")],
                            }
                        elif cb.get("type") == "tool_use":
                            blocks[index] = {
                                "type": "tool_use",
                                "id": cb["id"],
                                "name": cb["name"],
                                "json": "",
                            }
                            yield ToolCallStarted(index=index, id=cb["id"], name=cb["name"])
                    elif event_type == "content_block_delta":
                        index = int(data["index"])
                        delta = data.get("delta", {})
                        block = blocks.setdefault(
                            index,
                            {"type": "text", "parts": []}
                            if delta.get("type") == "text_delta"
                            else {"type": "tool_use", "id": "", "name": "", "json": ""},
                        )
                        if delta.get("type") == "text_delta":
                            text = delta.get("text", "")
                            block["parts"].append(text)
                            if text:
                                yield TextDelta(text=text)
                        elif delta.get("type") == "input_json_delta":
                            partial = delta.get("partial_json", "")
                            block["json"] += partial
                            if partial:
                                yield ToolCallArgsDelta(index=index, partial_json=partial)
                    elif event_type == "content_block_stop":
                        index = int(data["index"])
                        block = blocks.get(index)
                        if block and block.get("type") == "tool_use":
                            raw_json = block.get("json") or "{}"
                            try:
                                arguments = json.loads(raw_json)
                            except json.JSONDecodeError:
                                arguments = {"_raw": raw_json}
                            if not isinstance(arguments, dict):
                                arguments = {"value": arguments}
                            block["arguments"] = arguments
                            yield ToolCallReady(
                                index=index,
                                id=block["id"],
                                name=block["name"],
                                arguments=arguments,
                            )
                    elif event_type == "message_delta":
                        delta = data.get("delta", {})
                        if delta.get("stop_reason"):
                            stop_reason = delta["stop_reason"]
                        u = data.get("usage", {})
                        if "output_tokens" in u:
                            usage.output_tokens = int(u["output_tokens"] or 0)
                        for key in (
                            "input_tokens",
                            "cache_read_input_tokens",
                            "cache_creation_input_tokens",
                        ):
                            if u.get(key) is not None:
                                setattr(usage, key, int(u[key]))
                    elif event_type == "message_stop":
                        saw_done = True
                        break
                    elif event_type == "error":
                        err = data.get("error", {})
                        raise LLMError(
                            f"Anthropic stream error: {err.get('type')}: {err.get('message')}"
                        )
        except httpx.TransportError:
            raise
        except (httpx.HTTPError, OSError) as exc:
            raise _RetryableError(str(exc)) from exc

        if not saw_done and not blocks:
            raise LLMError("Anthropic stream ended without content")

        content_blocks: list[Any] = []
        for index in sorted(blocks):
            block = blocks[index]
            if block["type"] == "text":
                text = "".join(block.get("parts", []))
                if text:
                    content_blocks.append(TextBlock(type="text", text=text))
            else:
                content_blocks.append(
                    ToolUseBlock(
                        type="tool_use",
                        id=block.get("id", ""),
                        name=block.get("name", ""),
                        input=block.get("arguments", {}),
                    )
                )

        message = Message(role="assistant", content=content_blocks)
        yield StreamDone(message=message, usage=usage, stop_reason=stop_reason)
