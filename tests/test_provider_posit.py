import asyncio
import copy
import json
import time
import warnings
from pathlib import Path
from typing import Any, Optional

import httpx2
import pytest
import requests
from chatlas._provider import ModelInfo
from chatlas._provider_posit import (
    OAUTH_SCOPE,
    ChatPosit,
    PositAnthropicProvider,
    PositCredentials,
    PositHttpx2Auth,
    PositOpenAIProvider,
    _posit_error_message,
    list_models_posit,
    make_posit_error_hook,
    make_posit_error_hook_async,
)
from chatlas.types import Model
from openai import AsyncOpenAI, OpenAI, OpenAIError

from .conftest import is_dummy_credential


class _FakeResponse:
    def __init__(self, status_code: int, json_data: dict[str, Any]):
        self.status_code = status_code
        self._json_data = json_data

    def json(self) -> dict[str, Any]:
        return self._json_data

    @property
    def ok(self) -> bool:
        return self.status_code < 400

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"status {self.status_code}")


def test_get_token_returns_cached_token_when_not_expired(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cache_path = tmp_path / "posit-credentials.json"
    cache_path.write_text(
        json.dumps(
            {
                "access_token": "cached-token",
                "refresh_token": "cached-refresh",
                "expires_at": time.time() + 3600,
            }
        )
    )

    def fail_if_called(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("should not make a network call for a fresh token")

    monkeypatch.setattr("chatlas._provider_posit.requests.post", fail_if_called)

    creds = PositCredentials(cache_path=cache_path)
    assert creds.get_token() == "cached-token"


def test_get_token_refreshes_expired_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cache_path = tmp_path / "posit-credentials.json"
    cache_path.write_text(
        json.dumps(
            {
                "access_token": "old-token",
                "refresh_token": "old-refresh",
                "expires_at": time.time() - 10,
            }
        )
    )

    calls: list[dict[str, Any]] = []

    def fake_post(url: str, data: Optional[dict[str, Any]] = None, **kwargs: Any):
        calls.append({"url": url, "data": data})
        return _FakeResponse(
            200,
            {
                "access_token": "new-token",
                "refresh_token": "new-refresh",
                "expires_in": 3600,
            },
        )

    monkeypatch.setattr("chatlas._provider_posit.requests.post", fake_post)

    creds = PositCredentials(cache_path=cache_path)
    assert creds.get_token() == "new-token"

    assert len(calls) == 1
    assert calls[0]["data"]["grant_type"] == "refresh_token"
    assert calls[0]["data"]["refresh_token"] == "old-refresh"
    assert calls[0]["data"]["scope"] == OAUTH_SCOPE

    cached = json.loads(cache_path.read_text())
    assert cached["access_token"] == "new-token"


def test_get_token_falls_back_to_device_flow_when_refresh_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cache_path = tmp_path / "posit-credentials.json"
    cache_path.write_text(
        json.dumps(
            {
                "access_token": "old-token",
                "refresh_token": "old-refresh",
                "expires_at": time.time() - 10,
            }
        )
    )

    device_response = _FakeResponse(
        200,
        {
            "device_code": "device-abc",
            "user_code": "ABCD-1234",
            "verification_uri": "https://login.posit.cloud/device",
            "interval": 1,
            "expires_in": 60,
        },
    )
    poll_response = _FakeResponse(
        200,
        {
            "access_token": "fresh-token",
            "refresh_token": "fresh-refresh",
            "expires_in": 3600,
        },
    )

    def fake_post(url: str, data: Optional[dict[str, Any]] = None, **kwargs: Any):
        if data and data.get("grant_type") == "refresh_token":
            raise requests.HTTPError("refresh failed")
        if url.endswith("/device/authorize"):
            return device_response
        return poll_response

    monkeypatch.setattr("chatlas._provider_posit.requests.post", fake_post)
    monkeypatch.setattr("chatlas._provider_posit.time.sleep", lambda _: None)
    monkeypatch.setattr("chatlas._provider_posit.is_interactive", lambda: False)

    creds = PositCredentials(cache_path=cache_path)
    assert creds.get_token() == "fresh-token"


def test_get_token_runs_device_flow_when_no_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cache_path = tmp_path / "posit-credentials.json"

    device_response = _FakeResponse(
        200,
        {
            "device_code": "device-abc",
            "user_code": "ABCD-1234",
            "verification_uri": "https://login.posit.cloud/device",
            "interval": 1,
            "expires_in": 60,
        },
    )
    poll_response = _FakeResponse(
        200,
        {
            "access_token": "new-token",
            "refresh_token": "new-refresh",
            "expires_in": 3600,
        },
    )
    poll_calls: list[dict[str, Any]] = []

    def fake_post(url: str, data: Optional[dict[str, Any]] = None, **kwargs: Any):
        if url.endswith("/device/authorize"):
            return device_response
        poll_calls.append({"url": url, "data": data})
        return poll_response

    monkeypatch.setattr("chatlas._provider_posit.requests.post", fake_post)
    monkeypatch.setattr("chatlas._provider_posit.time.sleep", lambda _: None)
    monkeypatch.setattr("chatlas._provider_posit.is_interactive", lambda: False)

    creds = PositCredentials(cache_path=cache_path)
    assert creds.get_token() == "new-token"
    assert len(poll_calls) == 1
    assert poll_calls[0]["data"]["scope"] == OAUTH_SCOPE

    assert cache_path.exists()
    assert (cache_path.stat().st_mode & 0o777) == 0o600
    cached = json.loads(cache_path.read_text())
    assert cached["access_token"] == "new-token"


def test_device_flow_handles_pending_and_slow_down(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cache_path = tmp_path / "posit-credentials.json"

    device_response = _FakeResponse(
        200,
        {
            "device_code": "device-abc",
            "user_code": "ABCD-1234",
            "verification_uri": "https://login.posit.cloud/device",
            "interval": 1,
            "expires_in": 60,
        },
    )
    responses = [
        device_response,
        _FakeResponse(400, {"error": "authorization_pending"}),
        _FakeResponse(400, {"error": "slow_down"}),
        _FakeResponse(200, {"access_token": "final-token", "expires_in": 3600}),
    ]

    def fake_post(url: str, data: Optional[dict[str, Any]] = None, **kwargs: Any):
        return responses.pop(0)

    sleep_calls: list[float] = []
    monkeypatch.setattr("chatlas._provider_posit.requests.post", fake_post)
    monkeypatch.setattr("chatlas._provider_posit.time.sleep", sleep_calls.append)
    monkeypatch.setattr("chatlas._provider_posit.is_interactive", lambda: False)

    creds = PositCredentials(cache_path=cache_path)
    assert creds.get_token() == "final-token"
    assert sleep_calls == [1, 1, 6]  # interval starts at 1s, +5s after slow_down


def test_posit_error_message_for_credits_depleted():
    assert _posit_error_message(402, None) == "Your Posit AI credits are depleted."


def test_posit_error_message_for_account_not_found():
    message = _posit_error_message(403, {"error_type": "prism_account_not_found"})
    assert message is not None
    assert "service agreement" in message


def test_posit_error_message_for_nested_account_not_found():
    message = _posit_error_message(
        403, {"error": {"error_type": "prism_account_not_found"}}
    )
    assert message is not None
    assert "service agreement" in message


def test_posit_error_message_returns_none_for_unrecognized_errors():
    assert _posit_error_message(400, {"error": "bad request"}) is None
    assert _posit_error_message(500, None) is None
    assert _posit_error_message(403, {"error_type": "something_else"}) is None


def test_anthropic_error_hook_propagates_through_client_send():
    from anthropic import Anthropic, AnthropicError

    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            403, json={"error_type": "prism_account_not_found"}, request=request
        )

    client = Anthropic(
        api_key="not-used",
        base_url="https://gateway.posit.ai/anthropic/v1",
        http_client=httpx2.Client(
            auth=PositHttpx2Auth(lambda: "test-token"),
            transport=httpx2.MockTransport(handler),
            event_hooks={"response": [make_posit_error_hook(AnthropicError)]},
        ),
    )

    with pytest.raises(AnthropicError, match="service agreement"):
        client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=10,
            messages=[{"role": "user", "content": "hi"}],
        )


@pytest.mark.asyncio
async def test_anthropic_error_hook_propagates_through_async_client_send():
    from anthropic import AnthropicError, AsyncAnthropic

    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            403, json={"error_type": "prism_account_not_found"}, request=request
        )

    client = AsyncAnthropic(
        api_key="not-used",
        base_url="https://gateway.posit.ai/anthropic/v1",
        http_client=httpx2.AsyncClient(
            auth=PositHttpx2Auth(lambda: "test-token"),
            transport=httpx2.MockTransport(handler),
            event_hooks={
                "response": [make_posit_error_hook_async(AnthropicError)]
            },
        ),
    )

    with pytest.raises(AnthropicError, match="service agreement"):
        await client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=10,
            messages=[{"role": "user", "content": "hi"}],
        )


def test_posit_openai_provider_uses_httpx2_clients():
    provider = PositOpenAIProvider(
        base_url="https://gateway.posit.ai",
        credentials=lambda: "test-token",
    )

    try:
        assert isinstance(provider._client._client, httpx2.Client)
        assert isinstance(provider._async_client._client, httpx2.AsyncClient)
    finally:
        provider._client.close()
        asyncio.run(provider._async_client.close())


def test_posit_httpx2_auth_sets_bearer_token_and_strips_api_key():
    auth = PositHttpx2Auth(lambda: "test-token")
    request = httpx2.Request(
        "GET", "https://gateway.posit.ai/openai/v1/chat/completions"
    )
    request.headers["x-api-key"] = "not-used"

    sent_request = next(auth.sync_auth_flow(request))

    assert sent_request.headers["Authorization"] == "Bearer test-token"
    assert "x-api-key" not in sent_request.headers


def test_openai_httpx2_error_hook_propagates_through_client_send():
    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(402, json={}, request=request)

    client = OpenAI(
        api_key="not-used",
        base_url="https://gateway.posit.ai/openai/v1",
        http_client=httpx2.Client(
            auth=PositHttpx2Auth(lambda: "test-token"),
            transport=httpx2.MockTransport(handler),
            event_hooks={"response": [make_posit_error_hook(OpenAIError)]},
        ),
    )

    try:
        with pytest.raises(OpenAIError, match="credits are depleted"):
            client.chat.completions.create(
                model="qwen3-8b", messages=[{"role": "user", "content": "hi"}]
            )
    finally:
        client.close()


@pytest.mark.asyncio
async def test_openai_httpx2_error_hook_propagates_through_async_client_send():
    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(402, json={}, request=request)

    client = AsyncOpenAI(
        api_key="not-used",
        base_url="https://gateway.posit.ai/openai/v1",
        http_client=httpx2.AsyncClient(
            auth=PositHttpx2Auth(lambda: "test-token"),
            transport=httpx2.MockTransport(handler),
            event_hooks={"response": [make_posit_error_hook_async(OpenAIError)]},
        ),
    )

    try:
        with pytest.raises(OpenAIError, match="credits are depleted"):
            await client.chat.completions.create(
                model="qwen3-8b", messages=[{"role": "user", "content": "hi"}]
            )
    finally:
        await client.close()


def test_unrecognized_gateway_error_passes_through_unchanged():
    from anthropic import Anthropic, APIStatusError

    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(500, json={"error": {"message": "boom"}}, request=request)

    from anthropic import AnthropicError

    client = Anthropic(
        api_key="not-used",
        base_url="https://gateway.posit.ai/anthropic/v1",
        http_client=httpx2.Client(
            auth=PositHttpx2Auth(lambda: "test-token"),
            transport=httpx2.MockTransport(handler),
            event_hooks={"response": [make_posit_error_hook(AnthropicError)]},
        ),
    )

    with pytest.raises(APIStatusError):
        client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=10,
            messages=[{"role": "user", "content": "hi"}],
        )


def test_posit_anthropic_provider_uses_anthropic_flavor_base_url():
    provider = PositAnthropicProvider(
        base_url="https://gateway.posit.ai",
        credentials=lambda: "test-token",
    )
    # The anthropic SDK appends "/v1/messages" itself, so the base_url must
    # not also include "/v1" or requests 404 against the gateway.
    assert (
        str(provider._client.base_url).rstrip("/")
        == "https://gateway.posit.ai/anthropic"
    )


# Each Posit provider, the batch endpoint the provider it inherits from would
# call, and an endpoint the gateway is known to serve (the probe's control).
POSIT_BATCH_ENDPOINTS = [
    pytest.param(
        PositAnthropicProvider, "v1/messages/batches", "v1/messages", id="anthropic"
    ),
    pytest.param(PositOpenAIProvider, "batches", "chat/completions", id="openai"),
]


@pytest.mark.parametrize("provider_cls", [PositAnthropicProvider, PositOpenAIProvider])
def test_posit_providers_do_not_support_batch(provider_cls):
    provider = provider_cls(
        base_url="https://gateway.posit.ai",
        credentials=lambda: "test-token",
    )
    assert provider.has_batch_support() is False


@pytest.mark.skipif(
    is_dummy_credential("ANTHROPIC_API_KEY"),
    reason="This test requires live API calls",
)
@pytest.mark.parametrize("provider_cls,batch_path,control_path", POSIT_BATCH_ENDPOINTS)
def test_posit_gateway_still_lacks_batch_endpoints(
    provider_cls, batch_path, control_path
):
    """Fails once the gateway gains batch support, so we can turn it back on.

    The gateway routes requests before it authenticates them: a route it serves
    answers an unauthenticated POST with 401, and one it doesn't with 404. So
    this needs no Posit credentials.
    """
    provider = provider_cls(
        base_url="https://gateway.posit.ai",
        credentials=lambda: "test-token",
    )
    base_url = str(provider._client.base_url)

    control = requests.post(base_url + control_path, json={}, timeout=30)
    assert control.status_code == 401, (
        f"Expected the Posit gateway to answer an unauthenticated POST to "
        f"{base_url + control_path} with 401, but got {control.status_code}. "
        "Either the gateway is down or it no longer routes before it "
        "authenticates, in which case this probe needs a new approach."
    )

    batch = requests.post(base_url + batch_path, json={}, timeout=30)
    assert batch.status_code == 404, (
        f"The Posit gateway now answers POST {base_url + batch_path} with "
        f"{batch.status_code} rather than 404, so it may support batch "
        f"requests. Confirm by submitting a real batch through "
        f"`{provider_cls.__name__}.batch_submit()` and, if it works, delete "
        f"`{provider_cls.__name__}.has_batch_support()` and this test."
    )


def test_posit_openai_provider_uses_openai_flavor_base_url():
    provider = PositOpenAIProvider(
        base_url="https://gateway.posit.ai",
        credentials=lambda: "test-token",
    )
    assert (
        str(provider._client.base_url).rstrip("/")
        == "https://gateway.posit.ai/openai/v1"
    )


def test_posit_provider_list_models_delegates_to_list_models_posit(
    monkeypatch: pytest.MonkeyPatch,
):
    provider = PositAnthropicProvider(
        base_url="https://gateway.posit.ai",
        credentials=lambda: "test-token",
    )

    captured: dict[str, Any] = {}

    def fake_list_models_posit(base_url: str, credentials: Any) -> list[ModelInfo]:
        captured["base_url"] = base_url
        captured["credentials"] = credentials
        return [{"id": "claude-sonnet-4-6", "name": "Claude Sonnet 4.6"}]

    monkeypatch.setattr(
        "chatlas._provider_posit.list_models_posit", fake_list_models_posit
    )

    models = provider.list_models()

    assert models == [{"id": "claude-sonnet-4-6", "name": "Claude Sonnet 4.6"}]
    assert captured["base_url"] == "https://gateway.posit.ai"
    assert captured["credentials"]() == "test-token"


def test_list_models_posit_parses_response(monkeypatch: pytest.MonkeyPatch):
    response = _FakeResponse(
        200,
        {
            "chat": [
                {
                    "id": "claude-sonnet-4-6",
                    "display_name": "Claude Sonnet 4.6",
                    "max_context_length": 200_000,
                },
                {"id": "qwen3-8b", "display_name": "Qwen3 8B"},
            ]
        },
    )
    captured_headers: dict[str, str] = {}

    def fake_get(url: str, headers: Optional[dict[str, str]] = None, **kwargs: Any):
        captured_headers.update(headers or {})
        return response

    monkeypatch.setattr("chatlas._provider_posit.requests.get", fake_get)

    models = list_models_posit(
        base_url="https://gateway.posit.ai", credentials=lambda: "test-token"
    )

    assert models == [
        {
            "id": "claude-sonnet-4-6",
            "name": "Claude Sonnet 4.6",
            "max_context_length": 200_000,
        },
        {"id": "qwen3-8b", "name": "Qwen3 8B", "max_context_length": None},
    ]
    assert captured_headers["Authorization"] == "Bearer test-token"


def test_list_models_posit_raises_friendly_error(monkeypatch: pytest.MonkeyPatch):
    response = _FakeResponse(402, {})
    monkeypatch.setattr(
        "chatlas._provider_posit.requests.get", lambda *a, **k: response
    )

    with pytest.raises(RuntimeError, match="credits are depleted"):
        list_models_posit(credentials=lambda: "test-token")


def test_chat_posit_dispatches_to_anthropic_flavor():
    chat = ChatPosit(model="claude-sonnet-4-6", credentials=lambda: "test-token")
    assert isinstance(chat.provider, PositAnthropicProvider)


def test_chat_posit_dispatches_to_openai_flavor():
    chat = ChatPosit(model="qwen3-8b", credentials=lambda: "test-token")
    assert isinstance(chat.provider, PositOpenAIProvider)


def test_chat_posit_defaults_to_claude_sonnet():
    chat = ChatPosit(credentials=lambda: "test-token")
    assert chat.model == "claude-sonnet-5-5"


def test_chat_posit_custom_credentials_bypasses_device_flow(
    monkeypatch: pytest.MonkeyPatch,
):
    def fail_if_called(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("should not hit the network when credentials= is supplied")

    monkeypatch.setattr("chatlas._provider_posit.requests.post", fail_if_called)

    chat = ChatPosit(model="claude-sonnet-4-6", credentials=lambda: "test-token")
    assert isinstance(chat.provider, PositAnthropicProvider)
    assert chat.provider._credentials() == "test-token"


def test_chat_posit_importable_from_package_root():
    import chatlas

    assert chatlas.ChatPosit is ChatPosit


def test_chat_posit_set_model_switches_from_anthropic_to_openai():
    chat = ChatPosit(model="claude-sonnet-4-6", credentials=lambda: "test-token")
    chat.model = "qwen3-8b"

    assert isinstance(chat.provider, PositOpenAIProvider)
    assert chat.model == "qwen3-8b"
    assert (
        str(chat.provider._client.base_url).rstrip("/")
        == "https://gateway.posit.ai/openai/v1"
    )


def test_chat_posit_set_model_switches_from_openai_to_anthropic():
    chat = ChatPosit(model="qwen3-8b", credentials=lambda: "test-token")
    chat.model = "claude-sonnet-4-6"

    assert isinstance(chat.provider, PositAnthropicProvider)
    assert chat.model == "claude-sonnet-4-6"
    assert (
        str(chat.provider._client.base_url).rstrip("/")
        == "https://gateway.posit.ai/anthropic"
    )


def test_chat_posit_set_model_within_family_is_a_noop():
    chat = ChatPosit(model="claude-sonnet-4-6", credentials=lambda: "test-token")
    provider = chat.provider

    chat.model = "claude-opus-4-1"

    assert chat.provider is provider
    assert chat.model == "claude-opus-4-1"

    chat = ChatPosit(model="qwen3-8b", credentials=lambda: "test-token")
    provider = chat.provider

    chat.model = "gpt-4o"

    assert chat.provider is provider
    assert chat.model == "gpt-4o"


def test_chat_posit_set_model_carries_over_credentials():
    chat = ChatPosit(model="claude-sonnet-4-6", credentials=lambda: "test-token")
    chat.model = "qwen3-8b"
    assert chat.provider._credentials() == "test-token"

    chat.model = "claude-sonnet-4-6"
    assert chat.provider._credentials() == "test-token"


def test_chat_posit_set_model_preserves_cache_across_family_switches():
    chat = ChatPosit(
        model="claude-sonnet-4-6", cache="1h", credentials=lambda: "test-token"
    )

    chat.model = "qwen3-8b"
    assert isinstance(chat.provider, PositOpenAIProvider)

    chat.model = "claude-sonnet-4-6"
    assert isinstance(chat.provider, PositAnthropicProvider)
    assert chat.provider._cache == "1h"


def test_chat_posit_set_model_openai_start_honors_cache_on_switch():
    chat = ChatPosit(
        model="qwen3-8b", cache="none", credentials=lambda: "test-token"
    )

    chat.model = "claude-sonnet-4-6"

    assert isinstance(chat.provider, PositAnthropicProvider)
    assert chat.provider._cache == "none"


def test_chat_posit_set_model_preserves_custom_name_across_family_switches():
    provider = PositAnthropicProvider(
        base_url="https://gateway.posit.ai",
        credentials=lambda: "test-token",
        name="Custom",
    )

    openai_provider = provider.set_model("qwen3-8b")
    assert isinstance(openai_provider, PositOpenAIProvider)
    assert openai_provider.name == "Custom"

    anthropic_provider = openai_provider.set_model("claude-sonnet-4-6")
    assert isinstance(anthropic_provider, PositAnthropicProvider)
    assert anthropic_provider.name == "Custom"


def test_chat_posit_set_model_closes_old_provider_on_family_switch():
    chat = ChatPosit(model="claude-sonnet-4-6", credentials=lambda: "test-token")
    old_provider = chat.provider

    chat.model = "qwen3-8b"

    assert old_provider._client.is_closed()

    chat = ChatPosit(model="qwen3-8b", credentials=lambda: "test-token")
    old_provider = chat.provider

    chat.model = "claude-sonnet-4-6"

    assert old_provider._client.is_closed()


def test_chat_posit_set_model_within_family_does_not_close_provider():
    chat = ChatPosit(model="claude-sonnet-4-6", credentials=lambda: "test-token")

    chat.model = "claude-opus-4-1"

    assert not chat.provider._client.is_closed()


def test_posit_openai_provider_strict_keys_off_openai_prefix():
    # Only OpenAI's own models behind the gateway can be counted on to
    # enforce strict mode for structured outputs (ellmer#1135)
    provider = PositOpenAIProvider(
        base_url="https://gateway.posit.ai",
        credentials=lambda: "test-token",
    )
    assert provider._strict_flag(Model(name="openai/gpt-5")) is True
    assert provider._strict_flag(Model(name="qwen3-8b")) is None


def test_posit_swap_via_chat_model_doesnt_warn():
    chat = ChatPosit(model="claude-sonnet-4-6", credentials=lambda: "test-token")
    old = chat.provider
    closed: list[bool] = []
    old.close = lambda: closed.append(True)  # type: ignore[method-assign]
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        chat.model = "openai/gpt-5"
    assert isinstance(chat.provider, PositOpenAIProvider)
    assert closed == [True]
    assert chat.get_model_object().name == "openai/gpt-5"
    assert chat.provider._strict_flag(chat.get_model_object()) is True


def test_posit_fork_switching_strictness_doesnt_affect_original():
    from pydantic import BaseModel

    class Person(BaseModel):
        name: str

    chat = ChatPosit(model="qwen3-8b", credentials=lambda: "test-token")
    fork = copy.deepcopy(chat)
    fork.model = "openai/gpt-5"

    def schema(c):
        return c.provider._chat_perform_args(
            False, [], {}, Person, model=c.get_model_object()
        )["response_format"]["json_schema"]

    assert "strict" not in schema(chat)
    assert schema(fork)["strict"] is True
