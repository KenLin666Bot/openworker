"""HTTP-wire coverage for Anthropic-compatible endpoints.

These tests deliberately use the real ``anthropic`` SDK over an
``httpx.MockTransport``.  The provider's unit tests cover its converters with
SDK-shaped fakes; this file guards the actual URL, headers, JSON body, native
SSE framing, and canonical tool-loop replay that a compatible gateway sees.
"""

from __future__ import annotations

import json
from typing import Any

import anthropic
import httpx

from coworker.engine import _assistant_message, _tool_result_message
from coworker.providers.anthropic_provider import (
    DEFAULT_MAX_TOKENS,
    AnthropicProvider,
)


_GATEWAY_ROOT = "https://gateway.example"
_API_KEY = "gateway-test-token"
_MODEL = "gateway-exact-model-2026-07"


def _message_payload(
    *,
    message_id: str,
    content: list[dict[str, Any]],
    stop_reason: str,
) -> dict[str, Any]:
    return {
        "id": message_id,
        "type": "message",
        "role": "assistant",
        "model": _MODEL,
        "content": content,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {"input_tokens": 3, "output_tokens": 2},
    }


def _sdk_client(handler: httpx.MockTransport) -> tuple[anthropic.Anthropic, httpx.Client]:
    http_client = httpx.Client(transport=handler)
    return (
        anthropic.Anthropic(
            api_key=_API_KEY,
            base_url=_GATEWAY_ROOT,
            http_client=http_client,
        ),
        http_client,
    )


def test_real_sdk_nonstream_uses_native_messages_wire_contract() -> None:
    requests: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json=_message_payload(
                message_id="msg_nonstream",
                content=[{"type": "text", "text": "gateway reply", "citations": None}],
                stop_reason="end_turn",
            ),
        )

    sdk, http_client = _sdk_client(httpx.MockTransport(handle))
    try:
        turn = AnthropicProvider(client=sdk).complete(
            model=_MODEL,
            messages=[
                {"role": "system", "content": "Be concise."},
                {"role": "user", "content": "Hello"},
            ],
        )
    finally:
        http_client.close()

    assert len(requests) == 1
    request = requests[0]
    assert request.method == "POST"
    assert str(request.url) == f"{_GATEWAY_ROOT}/v1/messages"
    assert request.headers["x-api-key"] == _API_KEY
    assert request.headers["anthropic-version"] == "2023-06-01"
    assert request.headers["content-type"].split(";", 1)[0] == "application/json"

    body = json.loads(request.content)
    assert body == {
        "max_tokens": DEFAULT_MAX_TOKENS,
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "Hello"}]}
        ],
        "model": _MODEL,
        "system": "Be concise.",
    }
    assert turn.text == "gateway reply"
    assert turn.finish_reason == "stop"
    assert turn.tool_calls == []
    assert turn.raw.id == "msg_nonstream"


def _sse_event(event: str, payload: dict[str, Any]) -> bytes:
    encoded = json.dumps(payload, separators=(",", ":"))
    return f"event: {event}\ndata: {encoded}\n\n".encode()


class _FailAfterMessageStopStream(httpx.SyncByteStream):
    """A finite SSE response whose next read after ``message_stop`` is a failure."""

    def __init__(self, chunks: list[bytes]):
        self.chunks = chunks
        self.yield_count = 0
        self.closed = False

    def __iter__(self):
        for chunk in self.chunks:
            self.yield_count += 1
            yield chunk
        raise AssertionError(
            "provider read beyond Anthropic's message_stop waiting for another marker"
        )

    def close(self) -> None:
        self.closed = True


def test_real_sdk_stream_stops_and_closes_on_native_message_stop() -> None:
    sse_chunks = [
        _sse_event(
            "message_start",
            {
                "type": "message_start",
                "message": {
                    "id": "msg_stream",
                    "type": "message",
                    "role": "assistant",
                    "model": _MODEL,
                    "content": [],
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {"input_tokens": 1, "output_tokens": 0},
                },
            },
        ),
        _sse_event(
            "content_block_start",
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "text", "text": "", "citations": None},
            },
        ),
        _sse_event(
            "content_block_delta",
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {
                    "type": "text_delta",
                    "text": "native ",
                    "citations": None,
                },
            },
        ),
        _sse_event(
            "content_block_delta",
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {
                    "type": "text_delta",
                    "text": "SSE",
                    "citations": None,
                },
            },
        ),
        _sse_event(
            "content_block_stop",
            {"type": "content_block_stop", "index": 0},
        ),
        _sse_event(
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                "usage": {"output_tokens": 2},
            },
        ),
        _sse_event("message_stop", {"type": "message_stop"}),
    ]
    assert b"[DONE]" not in b"".join(sse_chunks)

    wire_stream = _FailAfterMessageStopStream(sse_chunks)
    requests: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=wire_stream,
        )

    sdk, http_client = _sdk_client(httpx.MockTransport(handle))
    try:
        chunks = list(
            AnthropicProvider(client=sdk).stream(
                model=_MODEL,
                messages=[{"role": "user", "content": "Stream this"}],
            )
        )
        # The provider, not client shutdown in the finally block, must close the
        # response immediately after the native terminal event.
        assert wire_stream.closed is True
    finally:
        http_client.close()

    assert len(requests) == 1
    assert str(requests[0].url) == f"{_GATEWAY_ROOT}/v1/messages"
    assert requests[0].headers["x-api-key"] == _API_KEY
    assert requests[0].headers["anthropic-version"] == "2023-06-01"
    assert json.loads(requests[0].content)["stream"] is True
    assert wire_stream.yield_count == len(sse_chunks)
    assert [chunk.text_delta for chunk in chunks[:-1]] == ["native ", "SSE"]
    assert chunks[-1].turn.text == "native SSE"
    assert chunks[-1].turn.finish_reason == "stop"


def test_real_sdk_tool_use_result_round_trip_replays_native_blocks() -> None:
    responses = [
        _message_payload(
            message_id="msg_tool",
            content=[
                {
                    "type": "thinking",
                    "thinking": "I need the lookup tool.",
                    "signature": "gateway-thinking-signature",
                },
                {
                    "type": "tool_use",
                    "id": "toolu_gateway_1",
                    "name": "lookup",
                    "input": {"query": "meaning"},
                },
            ],
            stop_reason="tool_use",
        ),
        _message_payload(
            message_id="msg_final",
            content=[
                {
                    "type": "text",
                    "text": "The gateway says 42.",
                    "citations": None,
                }
            ],
            stop_reason="end_turn",
        ),
    ]
    requests: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if len(requests) > len(responses):
            raise AssertionError("unexpected extra Anthropic Messages request")
        return httpx.Response(200, json=responses[len(requests) - 1])

    tools = [
        {
            "type": "function",
            "function": {
                "name": "lookup",
                "description": "Look up an answer.",
                "parameters": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                },
            },
        }
    ]
    initial_messages = [{"role": "user", "content": "Find the meaning."}]

    sdk, http_client = _sdk_client(httpx.MockTransport(handle))
    provider = AnthropicProvider(client=sdk)
    try:
        tool_turn = provider.complete(
            model=_MODEL,
            messages=initial_messages,
            tools=tools,
        )
        assert tool_turn.finish_reason == "tool_calls"
        assert tool_turn.reasoning == "I need the lookup tool."
        assert len(tool_turn.tool_calls) == 1
        assert tool_turn.tool_calls[0].id == "toolu_gateway_1"
        assert tool_turn.tool_calls[0].name == "lookup"
        assert tool_turn.tool_calls[0].arguments == {"query": "meaning"}

        # Use the engine's actual canonical history helpers. The second provider
        # call must turn their OpenAI-shaped messages back into native Anthropic
        # thinking, tool_use, and tool_result blocks.
        continued_messages = [
            *initial_messages,
            _assistant_message(tool_turn),
            _tool_result_message(tool_turn.tool_calls[0], {"answer": 42}),
        ]
        final_turn = provider.complete(
            model=_MODEL,
            messages=continued_messages,
            tools=tools,
        )
    finally:
        http_client.close()

    assert len(requests) == 2
    assert all(
        str(request.url) == f"{_GATEWAY_ROOT}/v1/messages"
        and request.headers["x-api-key"] == _API_KEY
        and request.headers["anthropic-version"] == "2023-06-01"
        for request in requests
    )
    first_body, second_body = (json.loads(request.content) for request in requests)
    assert first_body["model"] == second_body["model"] == _MODEL
    assert first_body["tools"] == second_body["tools"]

    sent_messages = second_body["messages"]
    assert [message["role"] for message in sent_messages] == [
        "user",
        "assistant",
        "user",
    ]
    assert sent_messages[1]["content"] == [
        {
            "type": "thinking",
            "thinking": "I need the lookup tool.",
            "signature": "gateway-thinking-signature",
        },
        {
            "type": "tool_use",
            "id": "toolu_gateway_1",
            "name": "lookup",
            "input": {"query": "meaning"},
        },
    ]
    tool_result = sent_messages[2]["content"]
    assert len(tool_result) == 1
    assert tool_result[0]["type"] == "tool_result"
    assert tool_result[0]["tool_use_id"] == "toolu_gateway_1"
    assert json.loads(tool_result[0]["content"]) == {"answer": 42}
    # Display/private canonical sidecars are converted, never leaked as ad-hoc
    # properties in the gateway's native Messages JSON.
    assert "reasoning" not in json.dumps(second_body)
    assert "_anthropic" not in json.dumps(second_body)

    assert final_turn.text == "The gateway says 42."
    assert final_turn.finish_reason == "stop"
    assert final_turn.tool_calls == []
