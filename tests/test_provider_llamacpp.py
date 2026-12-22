import email.message
import io
import urllib.error
import urllib.request

import orjson
import pytest
from chatlas import ChatLlamaCpp
from chatlas._provider_llamacpp import (
    LlamaCppProvider,
    has_llamacpp,
    llamacpp_model_info,
)

_MODELS = [
    {"id": "gemma3-1b", "meta": {"n_ctx": 32768}},
    {"id": "old-server"},
]
_MODEL_IDS = [m["id"] for m in _MODELS]


def test_llamacpp_model_info_reads_max_context_length():
    """A server that doesn't report `meta.n_ctx` (e.g. an older one) reports
    `None` for that model instead of failing."""

    def fake_urlopen(req, *args, **kwargs):
        assert req.full_url == "http://localhost:8080/v1/models"
        return io.BytesIO(orjson.dumps({"data": _MODELS}))

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(urllib.request, "urlopen", fake_urlopen)
        models = llamacpp_model_info("http://localhost:8080")

    assert models == [
        {"id": "gemma3-1b", "max_context_length": 32768},
        {"id": "old-server", "max_context_length": None},
    ]


def test_llamacpp_model_info_sends_api_key():
    captured: list[urllib.request.Request] = []

    def fake_urlopen(req, *args, **kwargs):
        captured.append(req)
        return io.BytesIO(orjson.dumps({"data": []}))

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(urllib.request, "urlopen", fake_urlopen)
        llamacpp_model_info("http://localhost:8080", api_key="secret")

    assert captured[0].get_header("Authorization") == "Bearer secret"


def test_has_llamacpp_true_on_http_error():
    """Any reply, even an error such as the 503 llama.cpp returns while the
    model is still loading, means a server is there."""

    def fake_urlopen(req, *args, **kwargs):
        raise urllib.error.HTTPError(
            req.full_url, 503, "Loading model", email.message.Message(), None
        )

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(urllib.request, "urlopen", fake_urlopen)
        assert has_llamacpp("http://localhost:8080") is True


def test_has_llamacpp_false_on_connection_failure():
    def fake_urlopen(req, *args, **kwargs):
        raise urllib.error.URLError("Connection refused")

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(urllib.request, "urlopen", fake_urlopen)
        assert has_llamacpp("http://localhost:8080") is False


def test_llamacpp_no_server(monkeypatch):
    monkeypatch.setattr(
        "chatlas._provider_llamacpp.has_llamacpp", lambda base_url, api_key: False
    )

    with pytest.raises(RuntimeError, match="Can't find a llama.cpp server"):
        ChatLlamaCpp(base_url="http://localhost:9999")


def test_llamacpp_no_model_loaded(monkeypatch):
    monkeypatch.setattr(
        "chatlas._provider_llamacpp.has_llamacpp", lambda base_url, api_key: True
    )
    monkeypatch.setattr(
        "chatlas._provider_llamacpp.llamacpp_model_info", lambda base_url, api_key: []
    )

    with pytest.raises(ValueError, match="no models available"):
        ChatLlamaCpp()


def test_llamacpp_uses_loaded_model_when_model_missing(monkeypatch):
    monkeypatch.setattr(
        "chatlas._provider_llamacpp.has_llamacpp", lambda base_url, api_key: True
    )
    monkeypatch.setattr(
        "chatlas._provider_llamacpp.llamacpp_model_info",
        lambda base_url, api_key: _MODELS,
    )

    chat = ChatLlamaCpp()

    assert chat.model == "gemma3-1b"


def test_llamacpp_unavailable_model(monkeypatch):
    monkeypatch.setattr(
        "chatlas._provider_llamacpp.has_llamacpp", lambda base_url, api_key: True
    )
    monkeypatch.setattr(
        "chatlas._provider_llamacpp.llamacpp_model_info",
        lambda base_url, api_key: _MODELS,
    )

    with pytest.raises(
        ValueError,
        match=r"Model 'not-a-real-model' is not available in llama\.cpp\. "
        r"Available models: gemma3-1b, old-server",
    ):
        ChatLlamaCpp(model="not-a-real-model")


def test_llamacpp_list_models(monkeypatch):
    monkeypatch.setattr(
        "chatlas._provider_llamacpp.has_llamacpp", lambda base_url, api_key: True
    )
    monkeypatch.setattr(
        "chatlas._provider_llamacpp.llamacpp_model_info",
        lambda base_url, api_key: _MODELS,
    )

    chat = ChatLlamaCpp()

    assert [m["id"] for m in chat.list_models()] == _MODEL_IDS


@pytest.mark.parametrize(
    "env_url,base_url,expected",
    [
        (None, None, "http://localhost:8080"),
        ("", None, "http://localhost:8080"),
        ("http://remote:8080/", None, "http://remote:8080"),
        ("http://remote:8080", "http://127.0.0.1:8080", "http://127.0.0.1:8080"),
    ],
    ids=["default", "empty-env-var", "env-var", "argument-beats-env-var"],
)
def test_llamacpp_base_url_from_env_var(monkeypatch, env_url, base_url, expected):
    if env_url is None:
        monkeypatch.delenv("LLAMACPP_BASE_URL", raising=False)
    else:
        monkeypatch.setenv("LLAMACPP_BASE_URL", env_url)
    monkeypatch.setattr(
        "chatlas._provider_llamacpp.has_llamacpp", lambda base_url, api_key: True
    )
    monkeypatch.setattr(
        "chatlas._provider_llamacpp.llamacpp_model_info",
        lambda base_url, api_key: _MODELS,
    )

    chat = ChatLlamaCpp(model="gemma3-1b", base_url=base_url)
    # The openai client adds a trailing slash to the URL it's given
    assert chat.provider.base_url == f"{expected}/v1/"


def test_llamacpp_base_url_from_env_var_is_not_logged(monkeypatch, caplog):
    """Using the env var is logged, but not the URL, which may hold credentials."""
    monkeypatch.setenv("LLAMACPP_BASE_URL", "http://user:secret@remote:8080")
    monkeypatch.setattr(
        "chatlas._provider_llamacpp.has_llamacpp", lambda base_url, api_key: True
    )
    monkeypatch.setattr(
        "chatlas._provider_llamacpp.llamacpp_model_info",
        lambda base_url, api_key: _MODELS,
    )

    with caplog.at_level("INFO", logger="chatlas"):
        ChatLlamaCpp(model="gemma3-1b")

    assert "LLAMACPP_BASE_URL" in caplog.text
    assert "secret" not in caplog.text


def test_llamacpp_api_key_from_env_var(monkeypatch):
    monkeypatch.setenv("LLAMACPP_API_KEY", "env-secret")

    seen_keys: list[str] = []

    def fake_has_llamacpp(base_url, api_key):
        seen_keys.append(api_key)
        return True

    monkeypatch.setattr("chatlas._provider_llamacpp.has_llamacpp", fake_has_llamacpp)
    monkeypatch.setattr(
        "chatlas._provider_llamacpp.llamacpp_model_info",
        lambda base_url, api_key: _MODELS,
    )

    ChatLlamaCpp(model="gemma3-1b")

    assert seen_keys == ["env-secret"]


def test_llamacpp_api_key_callable_is_resolved_for_discovery(monkeypatch):
    """A callable `api_key` is called to get a string for the plain HTTP
    requests used to check connectivity and list models (#563)."""
    seen_keys: list[str] = []

    def fake_has_llamacpp(base_url, api_key):
        seen_keys.append(api_key)
        return True

    monkeypatch.setattr("chatlas._provider_llamacpp.has_llamacpp", fake_has_llamacpp)
    monkeypatch.setattr(
        "chatlas._provider_llamacpp.llamacpp_model_info",
        lambda base_url, api_key: _MODELS,
    )

    chat = ChatLlamaCpp(model="gemma3-1b", api_key=lambda: "token-from-callable")

    assert seen_keys == ["token-from-callable"]
    # The callable itself (not a resolved string) is handed to the openai
    # client, so a refreshed token is picked up on later requests.
    provider = chat.provider
    assert isinstance(provider, LlamaCppProvider)
    assert callable(provider._api_key)


def test_llamacpp_supports_top_k(monkeypatch):
    monkeypatch.setattr(
        "chatlas._provider_llamacpp.has_llamacpp", lambda base_url, api_key: True
    )
    monkeypatch.setattr(
        "chatlas._provider_llamacpp.llamacpp_model_info",
        lambda base_url, api_key: _MODELS,
    )

    chat = ChatLlamaCpp(model="gemma3-1b")
    provider = chat.provider

    assert "top_k" in provider.supported_model_params()

    result = provider.translate_model_params({"top_k": 40, "temperature": 0.5})

    assert result["extra_body"] == {"top_k": 40}
    assert result["temperature"] == 0.5
