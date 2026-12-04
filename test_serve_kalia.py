from __future__ import annotations

import json
import pytest
import torch

from serve_kalia import (
    DEFAULT_SPECS,
    Registry,
    StopBuffer,
    build_arg_parser,
    content_to_text,
    create_app,
    normalize_stop,
    parse_model_ids,
    render_chat,
)

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402


class FakeEngine:
    """A deterministic stand-in; no weights, no tokenizer, no inference."""

    def __init__(self) -> None:
        self.spec = DEFAULT_SPECS["kalia-v031"]
        self.parameter_count = 57_856_256
        self.context_len = 1024
        self.chat_template = "kalia"
        self.last: dict | None = None

    def generate_events(self, prompt: str, **kwargs):
        self.last = {"prompt": prompt, **kwargs}
        yield {"type": "start", "prompt_tokens": 3, "max_new_tokens": 4}
        yield {"type": "text", "text": "hello "}
        yield {"type": "text", "text": "world"}
        yield {
            "type": "done",
            "finish_reason": "stop",
            "prompt_tokens": 3,
            "completion_tokens": 2,
            "total_tokens": 5,
            "usage": {
                "prompt_tokens": 3,
                "completion_tokens": 2,
                "total_tokens": 5,
            },
        }


def fake_registry() -> tuple[Registry, FakeEngine]:
    registry = Registry(
        [DEFAULT_SPECS["kalia-v031"]],
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    engine = FakeEngine()
    registry.engines[engine.spec.id] = engine
    return registry, engine


def make_client(*, api_key: str | None = None) -> tuple[TestClient, FakeEngine]:
    registry, engine = fake_registry()
    app = create_app(registry, api_key=api_key)
    return TestClient(app), engine


def test_parse_model_ids_rejects_unknown() -> None:
    assert parse_model_ids("kalia-v031, kalia-v150") == ["kalia-v031", "kalia-v150"]
    with pytest.raises(SystemExit):
        parse_model_ids("kalia-v031,not-a-model")


def test_kv_cache_is_on_by_default() -> None:
    parser = build_arg_parser()
    assert parser.parse_args(["--models", "kalia-v031"]).kv_cache is True
    assert (
        parser.parse_args(["--models", "kalia-v031", "--no-kv-cache"]).kv_cache
        is False
    )


def test_normalize_stop_deduplicates() -> None:
    assert normalize_stop("x") == ["x"]
    assert normalize_stop(["x", "x", "", "y"]) == ["x", "y"]
    assert normalize_stop(None) == []


def test_stop_buffer_holds_partial_stop() -> None:
    buffer = StopBuffer(["\nUser:"])
    assert buffer.push("Hello world") == "Hello "
    assert buffer.pending == "world"
    assert buffer.push("\nUser:") == "world"
    assert buffer.stopped is True
    assert buffer.flush() == ""


def test_stop_buffer_passes_text_without_stops() -> None:
    buffer = StopBuffer([])
    assert buffer.push("abc") == "abc"
    assert buffer.flush() == ""


def test_stop_buffer_finds_stop_at_flush() -> None:
    buffer = StopBuffer(["END"])
    assert buffer.push("hello END") == "hello "
    assert buffer.stopped is True
    assert buffer.flush() == ""


def test_content_to_text_handles_openai_parts() -> None:
    assert content_to_text("hi") == "hi"
    assert content_to_text([{"type": "text", "text": "a"}, {"type": "image_url"}]) == "a"


def test_render_chat_uses_x56_format() -> None:
    prompt = render_chat(
        [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Hi"},
        ]
    )
    assert prompt == "System: Be brief.\nUser: Hi\nAssistant: "


def test_render_chat_plain_mode() -> None:
    assert render_chat([{"role": "user", "content": "Hi"}], "plain") == "Hi\n"


def test_base_models_default_to_plain_continuation() -> None:
    assert DEFAULT_SPECS["kalia-v031"].chat_template == "plain"
    assert DEFAULT_SPECS["kalia-v150"].chat_template == "plain"


def test_chat_plain_mode_does_not_invent_roles() -> None:
    registry, engine = fake_registry()
    engine.chat_template = "plain"
    client = TestClient(create_app(registry))
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "kalia-v031",
            "messages": [{"role": "user", "content": "Hi"}],
        },
    )
    assert response.status_code == 200
    assert engine.last is not None
    assert engine.last["prompt"] == "Hi\n"


def test_models_endpoint() -> None:
    client, _ = make_client()
    response = client.get("/v1/models")
    assert response.status_code == 200
    body = response.json()
    assert body["object"] == "list"
    assert body["data"][0]["id"] == "kalia-v031"
    assert body["data"][0]["loaded"] is True
    assert body["data"][0]["parameters"] == 57_856_256


def test_completion_endpoint() -> None:
    client, engine = make_client()
    response = client.post(
        "/v1/completions",
        json={"model": "kalia-v031", "prompt": "Once", "max_tokens": 2},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["object"] == "text_completion"
    assert body["choices"][0]["text"] == "hello world"
    assert body["choices"][0]["finish_reason"] == "stop"
    assert body["usage"]["total_tokens"] == 5
    assert engine.last is not None
    assert engine.last["prompt"] == "Once"


def test_completion_accepts_max_completion_tokens() -> None:
    client, engine = make_client()
    response = client.post(
        "/v1/completions",
        json={
            "model": "kalia-v031",
            "prompt": "Once",
            "max_completion_tokens": 7,
        },
    )
    assert response.status_code == 200
    assert engine.last is not None
    assert engine.last["max_new_tokens"] == 7


def test_chat_endpoint_wraps_prompt_and_stops_at_next_user() -> None:
    client, engine = make_client()
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "kalia-v031",
            "messages": [{"role": "user", "content": "Hi"}],
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["object"] == "chat.completion"
    assert body["choices"][0]["message"]["content"] == "hello world"
    assert engine.last is not None
    assert engine.last["prompt"] == "User: Hi\nAssistant: "
    assert "\nUser:" in engine.last["stop"]


def test_chat_stream_has_openai_chunks_and_done() -> None:
    client, _ = make_client()
    with client.stream(
        "POST",
        "/v1/chat/completions",
        json={
            "model": "kalia-v031",
            "messages": [{"role": "user", "content": "Hi"}],
            "stream": True,
        },
    ) as response:
        assert response.status_code == 200
        text = "".join(response.iter_text())

    assert "data: [DONE]" in text
    chunks = [
        json.loads(line[len("data: "):])
        for line in text.splitlines()
        if line.startswith("data: ") and line != "data: [DONE]"
    ]
    assert chunks[0]["object"] == "chat.completion.chunk"
    assert chunks[0]["choices"][0]["delta"]["role"] == "assistant"
    content = "".join(
        chunk["choices"][0]["delta"].get("content", "")
        for chunk in chunks
        if chunk.get("choices")
    )
    assert content == "hello world"


def test_completion_stream_has_openai_chunks_and_done() -> None:
    client, _ = make_client()
    with client.stream(
        "POST",
        "/v1/completions",
        json={"model": "kalia-v031", "prompt": "Once", "stream": True},
    ) as response:
        assert response.status_code == 200
        text = "".join(response.iter_text())

    assert "data: [DONE]" in text
    chunks = [
        json.loads(line[len("data: "):])
        for line in text.splitlines()
        if line.startswith("data: ") and line != "data: [DONE]"
    ]
    content = "".join(
        chunk["choices"][0].get("text", "")
        for chunk in chunks
        if chunk.get("choices")
    )
    assert content == "hello world"


def test_playground_generate_stream() -> None:
    client, engine = make_client()
    with client.stream(
        "POST",
        "/api/generate",
        json={
            "model": "kalia-v031",
            "prompt": "Hi",
            "mode": "chat",
            "stream": True,
        },
    ) as response:
        assert response.status_code == 200
        text = "".join(response.iter_text())

    assert "data: [DONE]" in text
    assert '"type": "text"' in text
    assert engine.last is not None
    assert engine.last["prompt"] == "User: Hi\nAssistant: "


def test_auth_required_for_api_not_for_page() -> None:
    client, _ = make_client(api_key="secret")
    assert client.get("/").status_code == 200
    assert client.get("/health").status_code == 200
    assert client.get("/v1/models").status_code == 401
    assert (
        client.get(
            "/v1/models", headers={"Authorization": "Bearer secret"}
        ).status_code
        == 200
    )
    assert (
        client.get(
            "/v1/models", headers={"Authorization": "Bearer wrong"}
        ).status_code
        == 401
    )


def test_unknown_model_is_openai_error() -> None:
    client, _ = make_client()
    response = client.post(
        "/v1/completions",
        json={"model": "nope", "prompt": "x"},
    )
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "model_not_found"


def test_n_greater_than_one_is_rejected() -> None:
    client, _ = make_client()
    response = client.post(
        "/v1/completions",
        json={"model": "kalia-v031", "prompt": "x", "n": 2},
    )
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "unsupported_parameter"


def test_config_endpoint_reports_auth() -> None:
    client, _ = make_client(api_key="secret")
    body = client.get("/api/config").json()
    assert body["auth_required"] is True
    assert body["default_model"] == "kalia-v031"


def test_health_reports_loaded_model() -> None:
    client, _ = make_client()
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["models"][0]["loaded"] is True
