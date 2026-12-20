import io
import urllib.request

import orjson
import pytest
from chatlas import ChatOllama
from chatlas._provider_ollama import (
    is_local_ollama,
    ollama_model_details_cache,
    ollama_model_info,
)

_MODEL_IDS = ["qwen3:4b", "llama3.2"]
_MODELS = [
    {"id": "qwen3:4b", "created_at": "x", "size": 1},
    {"id": "llama3.2", "created_at": "x", "size": 1},
]


def test_ollama_reasoning_effort(monkeypatch):
    """reasoning_effort is passed through as a request body field."""
    monkeypatch.setattr("chatlas._provider_ollama.has_ollama", lambda base_url: True)
    monkeypatch.setattr(
        "chatlas._provider_ollama.ollama_model_ids", lambda base_url: _MODEL_IDS
    )

    chat = ChatOllama(model="qwen3:4b", reasoning_effort="none")
    assert chat.kwargs_chat == {"reasoning_effort": "none"}


def test_ollama_no_reasoning_effort_by_default(monkeypatch):
    monkeypatch.setattr("chatlas._provider_ollama.has_ollama", lambda base_url: True)
    monkeypatch.setattr(
        "chatlas._provider_ollama.ollama_model_ids", lambda base_url: _MODEL_IDS
    )

    chat = ChatOllama(model="llama3.2")
    assert chat.kwargs_chat == {}


@pytest.mark.parametrize(
    "env_url,base_url,expected",
    [
        (None, None, "http://localhost:11434"),
        ("", None, "http://localhost:11434"),
        ("http://remote:11434/", None, "http://remote:11434"),
        ("http://remote:11434", "http://127.0.0.1:11434", "http://127.0.0.1:11434"),
    ],
    ids=["default", "empty-env-var", "env-var", "argument-beats-env-var"],
)
def test_ollama_base_url_from_env_var(monkeypatch, env_url, base_url, expected):
    if env_url is None:
        monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
    else:
        monkeypatch.setenv("OLLAMA_BASE_URL", env_url)
    monkeypatch.setattr("chatlas._provider_ollama.has_ollama", lambda base_url: True)
    monkeypatch.setattr(
        "chatlas._provider_ollama.ollama_model_ids", lambda base_url: _MODEL_IDS
    )

    chat = ChatOllama(model="llama3.2", base_url=base_url)
    # The openai client adds a trailing slash to the URL it's given
    assert chat.provider.base_url == f"{expected}/v1/"


def test_ollama_base_url_from_env_var_is_not_logged(monkeypatch, caplog):
    """Using the env var is logged, but not the URL, which may hold credentials."""
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://user:secret@remote:11434")
    monkeypatch.setattr("chatlas._provider_ollama.has_ollama", lambda base_url: True)
    monkeypatch.setattr(
        "chatlas._provider_ollama.ollama_model_ids", lambda base_url: _MODEL_IDS
    )

    with caplog.at_level("INFO", logger="chatlas"):
        ChatOllama(model="llama3.2")

    assert "OLLAMA_BASE_URL" in caplog.text
    assert "secret" not in caplog.text


@pytest.mark.parametrize(
    "base_url,expected",
    [
        ("http://localhost:11434", True),
        ("http://127.0.0.1:11434", True),
        ("http://[::1]:11434", True),
        ("http://remote-host.example.com:11434", False),
        ("https://ollama.internal.example.org", False),
    ],
)
def test_is_local_ollama(base_url, expected):
    assert is_local_ollama(base_url) == expected


def test_ollama_local_connection_failure(monkeypatch):
    """A local endpoint that can't be reached keeps the local-install guidance."""
    monkeypatch.setattr("chatlas._provider_ollama.has_ollama", lambda base_url: False)

    with pytest.raises(RuntimeError, match="Can't find locally running ollama."):
        ChatOllama(model="llama3.2", base_url="http://localhost:11434")


def test_ollama_remote_connection_failure(monkeypatch):
    """A remote endpoint that can't be reached names the endpoint, not 'locally'."""
    monkeypatch.setattr("chatlas._provider_ollama.has_ollama", lambda base_url: False)

    with pytest.raises(
        RuntimeError,
        match=r"Can't connect to ollama at http://remote-host\.example\.com:11434\.",
    ):
        ChatOllama(model="llama3.2", base_url="http://remote-host.example.com:11434")


def test_ollama_model_none_can_list_models(monkeypatch):
    monkeypatch.setattr("chatlas._provider_ollama.has_ollama", lambda base_url: True)
    monkeypatch.setattr(
        "chatlas._provider_ollama.ollama_model_ids", lambda base_url: _MODEL_IDS
    )
    monkeypatch.setattr(
        "chatlas._provider_ollama.ollama_model_info", lambda base_url: _MODELS
    )

    chat = ChatOllama(base_url="http://localhost:11434")

    assert [m["id"] for m in chat.list_models()] == ["qwen3:4b", "llama3.2"]


def test_ollama_model_none_errors_when_chatting(monkeypatch):
    monkeypatch.setattr("chatlas._provider_ollama.has_ollama", lambda base_url: True)
    requested: list[str] = []

    def fake_model_ids(base_url: str) -> list[str]:
        requested.append(base_url)
        return _MODEL_IDS

    monkeypatch.setattr("chatlas._provider_ollama.ollama_model_ids", fake_model_ids)

    chat = ChatOllama(model=None, base_url="http://localhost:11434")

    with pytest.raises(
        ValueError, match="Must specify model. Available models: qwen3:4b, llama3.2"
    ):
        chat.chat("Hello")

    # Model discovery uses the server root, not the `/v1` chat endpoint.
    assert requested == ["http://localhost:11434"] * 2


def test_ollama_unavailable_model_local_guidance(monkeypatch):
    monkeypatch.setattr("chatlas._provider_ollama.has_ollama", lambda base_url: True)
    monkeypatch.setattr(
        "chatlas._provider_ollama.ollama_model_ids", lambda base_url: _MODEL_IDS
    )

    with pytest.raises(ValueError, match="not installed locally"):
        ChatOllama(model="not-a-real-model", base_url="http://localhost:11434")


def test_ollama_unavailable_model_remote_guidance(monkeypatch):
    monkeypatch.setattr("chatlas._provider_ollama.has_ollama", lambda base_url: True)
    monkeypatch.setattr(
        "chatlas._provider_ollama.ollama_model_ids", lambda base_url: _MODEL_IDS
    )

    with pytest.raises(
        ValueError,
        match=r"not available on http://remote-host\.example\.com:11434",
    ):
        ChatOllama(
            model="not-a-real-model",
            base_url="http://remote-host.example.com:11434",
        )


def test_ollama_model_with_explicit_latest_tag_accepted(monkeypatch):
    """ollama_model_ids() strips ':latest', so a model requested with the
    tag users copy straight from `ollama list` must still match."""
    monkeypatch.setattr("chatlas._provider_ollama.has_ollama", lambda base_url: True)
    monkeypatch.setattr(
        "chatlas._provider_ollama.ollama_model_ids", lambda base_url: _MODEL_IDS
    )

    ChatOllama(model="llama3.2:latest", base_url="http://localhost:11434")


def test_ollama_model_construction_does_not_fetch_per_model_details(monkeypatch):
    """Validating the model name at construction only hits `/api/tags`, not
    a per-model `/api/show` for every installed model (#1089)."""
    monkeypatch.setattr("chatlas._provider_ollama.has_ollama", lambda base_url: True)

    def fail_on_show(*args, **kwargs):
        raise AssertionError("ChatOllama() should not call /api/show")

    monkeypatch.setattr("chatlas._provider_ollama.ollama_model_details", fail_on_show)

    def fake_urlopen(url, *args, **kwargs):
        assert (url if isinstance(url, str) else url.full_url).endswith("/api/tags")
        return io.BytesIO(
            orjson.dumps(
                {
                    "models": [
                        {
                            "name": "qwen3:4b",
                            "modified_at": "2024-01-01T00:00:00Z",
                            "size": 1,
                        }
                    ]
                }
            )
        )

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    ChatOllama(model="qwen3:4b", base_url="http://localhost:11434")


def test_ollama_model_info_reports_max_context_length(monkeypatch):
    """Context length comes from a per-model `/api/show` call, keyed by the
    model's architecture (#1089)."""
    ollama_model_details_cache.clear()

    def fake_urlopen(url, *args, **kwargs):
        url = url if isinstance(url, str) else url.full_url
        if url.endswith("/api/show"):
            body = {
                "model_info": {
                    "general.architecture": "qwen3",
                    "qwen3.context_length": 32768,
                }
            }
        else:
            body = {
                "models": [
                    {
                        "name": "qwen3:4b",
                        "modified_at": "2024-01-01T00:00:00Z",
                        "size": 123,
                    }
                ]
            }
        return io.BytesIO(orjson.dumps(body))

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    models = ollama_model_info("http://localhost:11434")

    assert models == [
        {
            "id": "qwen3:4b",
            "created_at": "2024-01-01T00:00:00Z",
            "size": 123,
            "max_context_length": 32768,
        }
    ]


def test_ollama_no_model_still_errors_on_chat(monkeypatch):
    monkeypatch.setattr("chatlas._provider_ollama.has_ollama", lambda base_url: True)
    monkeypatch.setattr(
        "chatlas._provider_ollama.ollama_model_info", lambda base_url: _MODELS
    )
    monkeypatch.setattr(
        "chatlas._provider_ollama.ollama_model_ids", lambda base_url: _MODEL_IDS
    )

    chat = ChatOllama()
    assert [m["id"] for m in chat.list_models()] == ["qwen3:4b", "llama3.2"]
    with pytest.raises(ValueError, match="Must specify model"):
        chat.chat("hi", echo="none")
