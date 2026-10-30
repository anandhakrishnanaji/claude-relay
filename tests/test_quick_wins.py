"""Token streaming, unsupported-field handling, the run cap and Retry-After (4.1)."""

import asyncio
import json
import time
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

import claude_relay.completion as completion
from claude_relay import constants
from claude_relay.app import app

MODEL = "claude-haiku-4-5-20251001"
RESULT = {"subtype": "success", "is_error": False, "num_turns": 1, "result": "Hello there"}


def delta(text):
    return {"event": {"type": "content_block_delta", "delta": {"type": "text_delta", "text": text}}}


def post(path, payload, chunks, **env):
    captured = {}

    async def fake_run_completion(**kwargs):
        captured.update(kwargs)
        for chunk in chunks:
            yield chunk

    with (
        patch.object(completion, "validate_claude_code_auth", return_value=(True, {})),
        patch.object(completion.claude_cli, "run_completion", fake_run_completion),
        patch.multiple(constants, **env) if env else nullcontext(),
    ):
        response = TestClient(app, base_url="http://localhost").post(path, json=payload)
    return response, captured


def chat(chunks, **extra):
    payload = {"model": MODEL, "messages": [{"role": "user", "content": "hi"}], **extra}
    return post("/v1/chat/completions", payload, chunks)


def sse_texts(response):
    texts = []
    for line in response.text.splitlines():
        if line.startswith("data: {"):
            for choice in json.loads(line[6:]).get("choices", []):
                if choice.get("delta", {}).get("content"):
                    texts.append(choice["delta"]["content"])
    return texts


class TestTokenStreaming:
    def test_deltas_are_sent_and_the_whole_message_is_not_repeated(self):
        assistant = {"content": [{"type": "text", "text": "Hello there"}], "model": MODEL}
        response, _ = chat([delta("Hel"), delta("lo there"), assistant, RESULT], stream=True)
        assert sse_texts(response) == ["Hel", "lo there"]

    def test_whole_message_is_sent_when_the_sdk_sends_no_deltas(self):
        assistant = {"content": [{"type": "text", "text": "Hello there"}], "model": MODEL}
        response, _ = chat([assistant, RESULT], stream=True)
        assert sse_texts(response) == ["Hello there"]

    def test_non_streaming_uses_the_result_text(self):
        assistant = {"content": [{"type": "text", "text": "Hello there"}], "model": MODEL}
        response, _ = chat([delta("Hel"), delta("lo there"), assistant, RESULT])
        assert response.json()["choices"][0]["message"]["content"] == "Hello there"


ASSISTANT = {"content": [{"type": "text", "text": "ok"}], "model": MODEL}
TOOL = {"type": "function", "function": {"name": "f", "parameters": {}}}


class TestUnsupportedParams:
    @pytest.mark.parametrize(
        "extra,param",
        [
            ({"tools": [TOOL]}, "tools"),
            ({"functions": [{"name": "f"}]}, "functions"),
            ({"tool_choice": "required"}, "tool_choice"),
            ({"response_format": {"type": "json_object"}}, "response_format"),
        ],
    )
    def test_strict_mode_rejects_chat(self, extra, param):
        payload = {"model": MODEL, "messages": [{"role": "user", "content": "hi"}], **extra}
        response, captured = post(
            "/v1/chat/completions", payload, [ASSISTANT], REJECT_UNSUPPORTED_PARAMS=True
        )
        assert response.status_code == 400
        assert response.json()["error"]["param"] == param
        assert response.json()["error"]["type"] == "invalid_request_error"
        assert not captured  # Claude Code never ran

    @pytest.mark.parametrize(
        "extra",
        [
            {"tools": []},
            {"tool_choice": "auto"},
            {"tool_choice": "none"},
            {"response_format": {"type": "text"}},
        ],
    )
    def test_strict_mode_allows_no_op_values(self, extra):
        payload = {"model": MODEL, "messages": [{"role": "user", "content": "hi"}], **extra}
        response, _ = post(
            "/v1/chat/completions", payload, [ASSISTANT], REJECT_UNSUPPORTED_PARAMS=True
        )
        assert response.status_code == 200

    def test_strict_mode_rejects_messages_tools(self):
        payload = {
            "model": MODEL,
            "max_tokens": 10,
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"name": "f", "input_schema": {"type": "object"}}],
        }
        response, _ = post("/v1/messages", payload, [ASSISTANT], REJECT_UNSUPPORTED_PARAMS=True)
        assert response.status_code == 400
        assert response.json()["error"]["type"] == "invalid_request_error"

    def test_default_warns_and_answers(self, caplog):
        with caplog.at_level("WARNING"):
            response, _ = chat([ASSISTANT], tools=[TOOL])
        assert response.status_code == 200
        assert "Ignoring unsupported 'tools'" in caplog.text


class TestRunSlots:
    def test_busy_server_returns_503_with_retry_after(self):
        slots = asyncio.Semaphore(0)  # every slot taken
        with (
            patch.object(completion, "_run_slots", slots),
            patch.object(completion, "RUN_QUEUE_TIMEOUT", 0.01),
        ):
            response, captured = chat([ASSISTANT])
        assert response.status_code == 503
        assert response.headers["Retry-After"] == "5"
        assert not captured

    def test_slot_is_released_after_a_run(self):
        slots = asyncio.Semaphore(1)
        with patch.object(completion, "_run_slots", slots):
            for _ in range(3):
                assert chat([ASSISTANT])[0].status_code == 200


class TestRateLimit:
    def test_quota_report_is_recorded_and_sets_retry_after_on_429(self):
        resets_at = int(time.time()) + 120
        info = SimpleNamespace(
            status="rejected", rate_limit_type="five_hour", resets_at=resets_at, utilization=1.0
        )
        limited = {
            "subtype": "error_during_execution",
            "is_error": True,
            "num_turns": 1,
            "api_error_status": 429,
            "result": "rate limited",
        }
        with patch.object(completion, "last_rate_limit", None):
            response, _ = chat([{"rate_limit_info": info}, limited])
            assert completion.last_rate_limit["status"] == "rejected"
        assert response.status_code == 429, response.text
        assert 100 <= int(response.headers["Retry-After"]) <= 120
