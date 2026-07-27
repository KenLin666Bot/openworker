"""Tests for provider key detection + the live (read-only) Test/verify path. SDK-free: the
single httpx.get is monkeypatched so no network is touched."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from coworker.providers import detect_provider, verify_provider_key


# -- detect_provider ------------------------------------------------------------
@pytest.mark.parametrize(
    "key,expected",
    [
        ("sk-ant-api03-abc", "anthropic"),
        ("AIzaSyAbc123", "gemini"),
        ("sk-proj-abc", "openai"),
        ("sk_live_abc", "openai"),
        ("", None),
        ("   ", None),
        ("nonsense", None),
    ],
)
def test_detect_provider(key, expected):
    assert detect_provider(key) == expected


# -- verify_provider_key: status-code mapping + per-provider request shape -------
def _patch_get(
    monkeypatch,
    status=200,
    capture=None,
    raise_exc=None,
    payload=None,
    json_exc=None,
):
    if payload is None:
        payload = {"data": [{"id": "claude-test-model"}]}

    def fake_get(url, **kwargs):
        if capture is not None:
            capture["url"] = url
            capture.update(kwargs)
        if raise_exc is not None:
            raise raise_exc

        def json():
            if json_exc is not None:
                raise json_exc
            return payload

        return SimpleNamespace(status_code=status, json=json)

    monkeypatch.setattr("httpx.get", fake_get)


def test_verify_openai_ok(monkeypatch):
    cap: dict = {}
    _patch_get(monkeypatch, status=200, capture=cap)
    assert verify_provider_key("openai", api_key="sk-x") == {"ok": True}
    assert cap["url"] == "https://api.openai.com/v1/models"
    assert cap["headers"]["Authorization"] == "Bearer sk-x"


def test_verify_openai_custom_endpoint(monkeypatch):
    cap: dict = {}
    _patch_get(monkeypatch, status=200, capture=cap)
    verify_provider_key(
        "openai", api_key="sk-x", base_url="https://gw.example/openai/v1/"
    )
    # trailing slash trimmed, /models appended to the custom endpoint
    assert cap["url"] == "https://gw.example/openai/v1/models"


def test_verify_bad_key_is_invalid(monkeypatch):
    _patch_get(monkeypatch, status=401)
    assert verify_provider_key("openai", api_key="sk-bad") == {
        "ok": False,
        "error": "Invalid API key.",
    }


def test_verify_anthropic_headers(monkeypatch):
    cap: dict = {}
    _patch_get(monkeypatch, status=200, capture=cap)
    res = verify_provider_key("anthropic", api_key="sk-ant-x")
    assert res == {
        "ok": True,
        "models": ["claude-test-model"],
        "normalized_base_url": None,
    }
    assert cap["url"] == "https://api.anthropic.com/v1/models"
    assert cap["headers"]["x-api-key"] == "sk-ant-x"
    assert cap["headers"]["anthropic-version"] == "2023-06-01"
    assert cap["headers"]["Content-Type"] == "application/json"
    assert cap["follow_redirects"] is False


@pytest.mark.parametrize(
    "value,root",
    [
        ("https://gateway.example", "https://gateway.example"),
        ("https://gateway.example/v1", "https://gateway.example"),
        ("https://gateway.example/v1/messages/", "https://gateway.example"),
        (
            "https://gateway.example/tenant/v1/models",
            "https://gateway.example/tenant",
        ),
    ],
)
def test_verify_anthropic_custom_endpoint_uses_gateway_models(
    monkeypatch, value, root
):
    cap: dict = {}
    _patch_get(
        monkeypatch,
        capture=cap,
        payload={"data": [{"id": "vendor/claude-exact"}]},
    )
    res = verify_provider_key(
        "anthropic",
        api_key="gateway-token",
        base_url=value,
    )
    assert res == {
        "ok": True,
        "models": ["vendor/claude-exact"],
        "normalized_base_url": root,
    }
    assert cap["url"] == root + "/v1/models"
    assert cap["headers"] == {
        "x-api-key": "gateway-token",
        "anthropic-version": "2023-06-01",
        "Content-Type": "application/json",
    }
    assert cap["follow_redirects"] is False


def test_verify_anthropic_preserves_exact_model_ids_and_deduplicates(monkeypatch):
    _patch_get(
        monkeypatch,
        payload={
            "models": [
                "gateway/claude:latest",
                {"id": "claude-alias-20260727"},
                {"id": "gateway/claude:latest"},
                {"id": " padded-id "},
                {"id": ""},
                {"name": "missing-id"},
                17,
            ]
        },
    )
    res = verify_provider_key(
        "anthropic",
        api_key="gateway-token",
        base_url="https://gateway.example",
    )
    assert res["ok"] is True
    assert res["models"] == [
        "gateway/claude:latest",
        "claude-alias-20260727",
    ]


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"data": []},
        {"models": [{"name": "not-an-id"}]},
        {"data": [{"id": " padded "}]},
    ],
)
def test_verify_anthropic_rejects_empty_or_unusable_model_directory(
    monkeypatch, payload
):
    _patch_get(monkeypatch, payload=payload)
    res = verify_provider_key(
        "anthropic",
        api_key="gateway-token",
        base_url="https://gateway.example",
    )
    assert res == {
        "ok": False,
        "error": "Anthropic-compatible /v1/models returned no usable model IDs.",
    }


def test_verify_anthropic_rejects_non_json_model_directory(monkeypatch):
    _patch_get(monkeypatch, json_exc=ValueError("not json"))
    res = verify_provider_key(
        "anthropic",
        api_key="gateway-token",
        base_url="https://gateway.example",
    )
    assert res == {
        "ok": False,
        "error": "Anthropic-compatible /v1/models did not return JSON.",
    }


def test_verify_anthropic_invalid_endpoint_never_makes_request(monkeypatch):
    called = False

    def fake_get(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("network must not be called")

    monkeypatch.setattr("httpx.get", fake_get)
    res = verify_provider_key(
        "anthropic",
        api_key="gateway-token",
        base_url="http://remote.example/v1/messages",
    )
    assert res["ok"] is False
    assert "must use HTTPS" in res["error"]
    assert called is False


def test_verify_gemini_key_param(monkeypatch):
    cap: dict = {}
    _patch_get(monkeypatch, status=200, capture=cap)
    verify_provider_key("gemini", api_key="AIza-x")
    assert cap["params"]["key"] == "AIza-x"


def test_verify_ollama_uses_v1_models_no_key(monkeypatch):
    cap: dict = {}
    _patch_get(monkeypatch, status=200, capture=cap)
    verify_provider_key("ollama", base_url="http://localhost:11434")
    assert cap["url"] == "http://localhost:11434/v1/models"
    assert "headers" not in cap  # keyless


def test_verify_network_error_is_clean(monkeypatch):
    _patch_get(monkeypatch, raise_exc=ConnectionError("boom"))
    res = verify_provider_key("openai", api_key="sk-x")
    assert res["ok"] is False
    assert "Couldn't reach" in res["error"]


def test_verify_unexpected_status(monkeypatch):
    _patch_get(monkeypatch, status=500)
    res = verify_provider_key("anthropic", api_key="sk-ant-x")
    assert res["ok"] is False
    assert "500" in res["error"]
