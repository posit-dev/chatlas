import io
import urllib.request

import orjson
import pytest
from chatlas import ChatLMStudio
from chatlas._provider_lmstudio import has_lmstudio, lmstudio_model_info

from .conftest import assert_tools_simple, assert_turns_existing, assert_turns_system


def lmstudio_chat_fun(**kwargs):
    """Create a ChatLMStudio instance using a locally loaded model."""
    skip_if_no_lmstudio()
    models = lmstudio_model_info("http://localhost:1234")
    if not models:
        pytest.skip("No models loaded in LM Studio")
    # Prefer known-good models; fall back to whatever is loaded
    preferred = ["google/gemma-4-26b-a4b", "zai-org/glm-4.7-flash"]
    model_ids = [m["id"] for m in models]
    candidates = [m for m in preferred if m in model_ids] + model_ids
    return ChatLMStudio(model=candidates[0], **kwargs)


def skip_if_no_lmstudio():
    if not has_lmstudio():
        pytest.skip("LM Studio not found")


def test_lmstudio_simple_request():
    chat = lmstudio_chat_fun(system_prompt="Be as terse as possible; no punctuation")
    chat.chat("What is 1 + 1?")
    turn = chat.get_last_turn()
    assert turn is not None
    assert turn.tokens is not None
    assert turn.tokens[0] > 0
    assert turn.tokens[1] > 0
    assert turn.finish_reason == "success"


def test_lmstudio_simple_streaming_request():
    chat = lmstudio_chat_fun(system_prompt="Be as terse as possible; no punctuation")
    res = []
    for chunk in chat.stream("What is 1 + 1?"):
        res.append(chunk)
    assert "2" in "".join(res)


def test_lmstudio_respects_turns_interface():
    assert_turns_system(lmstudio_chat_fun)
    assert_turns_existing(lmstudio_chat_fun)


def test_lmstudio_tool_variations():
    assert_tools_simple(lmstudio_chat_fun)


def test_lmstudio_list_models():
    skip_if_no_lmstudio()
    chat = lmstudio_chat_fun()
    models = chat.list_models()
    assert models is not None
    assert isinstance(models, list)
    assert len(models) > 0
    assert "id" in models[0]


def test_lmstudio_error_no_model():
    skip_if_no_lmstudio()
    models = lmstudio_model_info("http://localhost:1234")
    if not models:
        pytest.skip("No models loaded in LM Studio")
    model_ids = [m["id"] for m in models]
    with pytest.raises(ValueError, match="Must specify model"):
        ChatLMStudio(model=None)
    # Error message includes the list of available models
    with pytest.raises(ValueError, match=model_ids[0]):
        ChatLMStudio(model=None)


def test_lmstudio_error_model_not_loaded():
    skip_if_no_lmstudio()
    with pytest.raises(ValueError, match="not available in LM Studio"):
        ChatLMStudio(model="this-model-does-not-exist/fake-v1")


def test_lmstudio_model_info_reports_max_context_length(
    monkeypatch: pytest.MonkeyPatch,
):
    """LM Studio's context length comes from its native `/api/v1/models`
    endpoint, keyed by `key` rather than the OpenAI-compatible `id` (#1089)."""

    def fake_urlopen(req: urllib.request.Request, *args, **kwargs):
        if req.full_url.endswith("/api/v1/models"):
            body = {
                "models": [
                    {"key": "zai-org/glm-4.7-flash", "max_context_length": 131072}
                ]
            }
        else:
            body = {"data": [{"id": "zai-org/glm-4.7-flash", "object": "model"}]}
        return io.BytesIO(orjson.dumps(body))

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    models = lmstudio_model_info("http://localhost:1234")

    assert models == [
        {"id": "zai-org/glm-4.7-flash", "max_context_length": 131072},
    ]


def test_lmstudio_no_server():
    with pytest.raises(RuntimeError, match="Can't find locally running LM Studio"):
        ChatLMStudio(
            model="any-model",
            base_url="http://localhost:9999",
        )


@pytest.mark.parametrize(
    "env_url,base_url,expected",
    [
        (None, None, "http://localhost:1234"),
        ("", None, "http://localhost:1234"),
        ("http://remote:1234/", None, "http://remote:1234"),
        ("http://remote:1234", "http://127.0.0.1:1234", "http://127.0.0.1:1234"),
    ],
    ids=["default", "empty-env-var", "env-var", "argument-beats-env-var"],
)
def test_lmstudio_base_url_from_env_var(monkeypatch, env_url, base_url, expected):
    if env_url is None:
        monkeypatch.delenv("LMSTUDIO_BASE_URL", raising=False)
    else:
        monkeypatch.setenv("LMSTUDIO_BASE_URL", env_url)
    monkeypatch.setattr(
        "chatlas._provider_lmstudio.has_lmstudio", lambda base_url, api_key: True
    )
    monkeypatch.setattr(
        "chatlas._provider_lmstudio.lmstudio_model_info",
        lambda base_url, api_key: [{"id": "m", "max_context_length": None}],
    )

    chat = ChatLMStudio(model="m", base_url=base_url)
    # The openai client adds a trailing slash to the URL it's given
    assert chat.provider.base_url == f"{expected}/v1/"


def test_lmstudio_base_url_from_env_var_is_not_logged(monkeypatch, caplog):
    """Using the env var is logged, but not the URL, which may hold credentials."""
    monkeypatch.setenv("LMSTUDIO_BASE_URL", "http://user:secret@remote:1234")
    monkeypatch.setattr(
        "chatlas._provider_lmstudio.has_lmstudio", lambda base_url, api_key: True
    )
    monkeypatch.setattr(
        "chatlas._provider_lmstudio.lmstudio_model_info",
        lambda base_url, api_key: [{"id": "m", "max_context_length": None}],
    )

    with caplog.at_level("INFO", logger="chatlas"):
        ChatLMStudio(model="m")

    assert "LMSTUDIO_BASE_URL" in caplog.text
    assert "secret" not in caplog.text
