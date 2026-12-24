from __future__ import annotations

import json

import httpx
import pytest

from clausedock.config import ProviderConfig
from clausedock.llm import AnthropicProvider, LLMError
from clausedock.llm import anthropic as anthropic_module
from clausedock.models import (
    Message,
    TextBlock,
    ToolResultBlock,
    ToolUseBlock,
)
from clausedock.tools import ReadTool


def _sse(events: list[dict]) -> bytes:
    return "".join(
        f"event: {ev['type']}\ndata: {json.dumps(ev)}\n\n" for ev in events
    ).encode("utf-8")


def _stream_events() -> list[dict]:
    return [
        {
            "type": "message_start",
            "message": {
                "id": "msg_1",
                "usage": {
                    "input_tokens": 12,
                    "cache_read_input_tokens": 5,
                    "cache_creation_input_tokens": 3,
                    "output_tokens": 0,
                },
            },
        },
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Let me "}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "read."}},
        {"type": "content_block_stop", "index": 0},
        {
            "type": "content_block_start",
            "index": 1,
            "content_block": {"type": "tool_use", "id": "toolu_1", "name": "Read", "input": {}},
        },
        {
            "type": "content_block_delta",
            "index": 1,
            "delta": {"type": "input_json_delta", "partial_json": '{"path":'},
        },
        {
            "type": "content_block_delta",
            "index": 1,
            "delta": {"type": "input_json_delta", "partial_json": '"a.txt"}'},
        },
        {"type": "content_block_stop", "index": 1},
        {
            "type": "message_delta",
            "delta": {"stop_reason": "tool_use"},
            "usage": {"output_tokens": 7},
        },
        {"type": "message_stop"},
    ]


async def test_stream_parses_text_and_tool_calls_and_request_payload():
    captured: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_sse(_stream_events()),
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = AnthropicProvider(
            ProviderConfig(api_key="test-key", model="claude-test", base_url="http://mock"),
            client=client,
        )
        messages = [
            Message.user("看看 a.txt"),
            Message(
                role="assistant",
                content=[ToolUseBlock(id="toolu_0", name="Read", input={"path": "x.txt"})],
            ),
            Message.from_tool_results(
                [ToolResultBlock(tool_use_id="toolu_0", content="boom", is_error=True)]
            ),
        ]
        events = [
            ev
            async for ev in provider.stream(
                system="You are a test agent.", messages=messages, tools=[ReadTool().spec()]
            )
        ]

    assert [e.type for e in events] == [
        "text_delta",
        "text_delta",
        "tool_call_started",
        "tool_call_args_delta",
        "tool_call_args_delta",
        "tool_call_ready",
        "stream_done",
    ]
    ready = events[5]
    assert ready.id == "toolu_1" and ready.name == "Read"
    assert ready.arguments == {"path": "a.txt"}

    done = events[-1]
    assert done.stop_reason == "tool_use"
    assert done.usage.input_tokens == 12
    assert done.usage.output_tokens == 7
    assert done.usage.cache_read_input_tokens == 5
    assert done.usage.cache_creation_input_tokens == 3
    assert done.usage.prompt_tokens == 20 and done.usage.total_tokens == 27
    assert len(done.message.content) == 2
    assert isinstance(done.message.content[0], TextBlock)
    assert done.message.content[0].text == "Let me read."
    tool_block = done.message.content[1]
    assert isinstance(tool_block, ToolUseBlock)
    assert tool_block.id == "toolu_1" and tool_block.input == {"path": "a.txt"}

    assert len(captured) == 1
    req = captured[0]
    assert str(req.url) == "http://mock/v1/messages"
    assert req.headers["x-api-key"] == "test-key"
    assert req.headers["anthropic-version"] == "2023-06-01"
    body = json.loads(req.content)
    assert body["model"] == "claude-test" and body["stream"] is True
    assert body["max_tokens"] == 8192
    assert body["system"][0]["text"] == "You are a test agent."
    assert body["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert body["tools"][0]["name"] == "Read"
    assert "input_schema" in body["tools"][0]
    assert body["messages"][0] == {"role": "user", "content": [{"type": "text", "text": "看看 a.txt"}]}
    assert body["messages"][1]["content"][0]["type"] == "tool_use"
    tr = body["messages"][2]["content"][0]
    assert tr["type"] == "tool_result" and tr["tool_use_id"] == "toolu_0"
    assert tr["is_error"] is True and tr["content"] == "boom"


async def test_http_error_raises_llm_error():
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": {"type": "authentication_error"}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = AnthropicProvider(
            ProviderConfig(api_key="bad", base_url="http://mock", max_retries=0),
            client=client,
        )
        with pytest.raises(LLMError, match="HTTP 401"):
            async for _ in provider.stream(system="", messages=[Message.user("hi")], tools=[]):
                pass


async def test_missing_api_key_is_reported():
    provider = AnthropicProvider(ProviderConfig(api_key="", base_url="http://mock"))
    with pytest.raises(LLMError, match="ANTHROPIC_API_KEY"):
        async for _ in provider.stream(system="", messages=[Message.user("hi")], tools=[]):
            pass


async def test_retryable_error_is_retried(monkeypatch):
    calls = {"n": 0}

    async def no_sleep(_seconds):
        return None

    monkeypatch.setattr(anthropic_module.asyncio, "sleep", no_sleep)

    def handler(_request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(503, text="overloaded")
        events = [
            {
                "type": "message_start",
                "message": {"id": "m", "usage": {"input_tokens": 3, "output_tokens": 0}},
            },
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "ok"}},
            {"type": "content_block_stop", "index": 0},
            {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 1}},
            {"type": "message_stop"},
        ]
        return httpx.Response(200, content=_sse(events))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = AnthropicProvider(
            ProviderConfig(api_key="k", base_url="http://mock", max_retries=2),
            client=client,
        )
        events = [
            ev async for ev in provider.stream(system="", messages=[Message.user("hi")], tools=[])
        ]
    assert calls["n"] == 2
    assert events[-1].message.text() == "ok"
    assert events[-1].usage.total_tokens == 4
