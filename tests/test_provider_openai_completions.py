import base64
from typing import Optional, cast

import httpx
import pytest
from chatlas import ChatOpenAICompletions
from chatlas._content import (
    ContentDocument,
    ContentImageInline,
    ContentPDF,
    ContentAudio,
    ContentText,
    ContentThinking,
    ContentThinkingDelta,
    ContentToolRequest,
    ContentToolResult,
    ContentUploaded,
)
from chatlas._model import Model
from chatlas._provider_openai_completions import OpenAICompletionsProvider
from chatlas._provider_openai_completions import (
    normalize_finish_reason as completions_normalize_finish_reason,
)
from chatlas._tools import Tool
from chatlas._turn import AssistantTurn, UserTurn
from openai.types.chat import ChatCompletion, ChatCompletionChunk
from pydantic import BaseModel

from .conftest import (
    assert_audio_local,
    assert_data_extraction,
    assert_images_inline,
    assert_images_remote,
    assert_list_models,
    assert_pdf_local,
    assert_pdf_remote,
    assert_tools_async,
    assert_tools_parallel,
    assert_tools_sequential,
    assert_tools_simple,
    assert_tools_simple_stream_content,
    assert_turns_existing,
    assert_turns_system,
)


def test_normalize_finish_reason_maps_known_reasons():
    assert completions_normalize_finish_reason("stop") == "success"
    assert completions_normalize_finish_reason("length") == "max_tokens"
    assert completions_normalize_finish_reason("content_filter") == "content_filter"
    assert completions_normalize_finish_reason("tool_calls") == "tool_use"
    assert completions_normalize_finish_reason("model_length") == "context_window"


def test_normalize_finish_reason_passes_through_unknown():
    assert completions_normalize_finish_reason("function_call") == "function_call"


def test_normalize_finish_reason_handles_none():
    assert completions_normalize_finish_reason(None) is None


def _refusal_completion():
    return ChatCompletion.model_validate(
        {
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "created": 0,
            "model": "test-model",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "refusal": "I'm sorry, I can't help with that.",
                    },
                }
            ],
        }
    )


def test_refusal_is_kept_as_text_and_reported_as_content_filter():
    turn = OpenAICompletionsProvider._response_as_turn(
        _refusal_completion(), has_data_model=False
    )
    assert turn.text == "I'm sorry, I can't help with that."
    assert turn.finish_reason == "content_filter"


def test_refusal_with_a_data_model_reports_the_content_filter():
    with pytest.raises(Exception, match="content moderation"):
        OpenAICompletionsProvider._response_as_turn(
            _refusal_completion(), has_data_model=True
        )


def test_streamed_refusal_is_yielded_and_ends_the_turn():
    def chunk(delta, finish_reason=None):
        return ChatCompletionChunk.model_validate(
            {
                "id": "chatcmpl-1",
                "object": "chat.completion.chunk",
                "created": 0,
                "model": "test-model",
                "choices": [
                    {"index": 0, "delta": delta, "finish_reason": finish_reason}
                ],
            }
        )

    provider = OpenAICompletionsProvider(api_key="test-key")
    chunks = [
        chunk({"role": "assistant", "content": None}),
        chunk({"refusal": "I'm sorry, "}),
        chunk({"refusal": "I can't help with that."}),
        chunk({}, finish_reason="stop"),
    ]

    completion = None
    streamed = []
    for c in chunks:
        completion = provider.stream_merge_chunks(completion, c)
        streamed += [x.text for x in provider.stream_content(c, completion)]
    turn = provider.stream_turn(completion, has_data_model=False)

    assert "".join(streamed) == "I'm sorry, I can't help with that."
    assert turn.text == "I'm sorry, I can't help with that."
    assert turn.finish_reason == "content_filter"


def test_streamed_refusal_with_empty_content_is_yielded():
    # Some servers send `content: ""` alongside the refusal instead of
    # omitting content entirely
    chunk = ChatCompletionChunk.model_validate(
        {
            "id": "chatcmpl-1",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "test-model",
            "choices": [
                {
                    "index": 0,
                    "delta": {"content": "", "refusal": "I can't help."},
                    "finish_reason": None,
                }
            ],
        }
    )

    provider = OpenAICompletionsProvider(api_key="test-key")
    contents = provider.stream_content(chunk, provider.stream_merge_chunks(None, chunk))

    assert [x.text for x in contents] == ["I can't help."]


@pytest.mark.vcr
def test_openai_simple_request():
    chat = ChatOpenAICompletions(
        model="gpt-5.4",
        system_prompt="Be as terse as possible; no punctuation",
    )
    chat.chat("What is 1 + 1?")
    turn = chat.get_last_turn()
    assert turn is not None
    assert turn.tokens is not None
    assert len(turn.tokens) == 3
    assert turn.tokens[0] == 26
    # Not testing turn.tokens[1] because it's not deterministic. Typically 1 or 2.
    assert turn.finish_reason == "success"


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_openai_simple_streaming_request():
    chat = ChatOpenAICompletions(
        model="gpt-5.4",
        system_prompt="Be as terse as possible; no punctuation",
    )
    res = []
    async for x in await chat.stream_async("What is 1 + 1?"):
        res.append(x)
    assert "2" in "".join(res)
    turn = chat.get_last_turn()
    assert turn is not None
    assert turn.finish_reason == "success"


@pytest.mark.vcr
def test_openai_respects_turns_interface():
    def chat_fun(**kwargs):
        return ChatOpenAICompletions(model="gpt-5.4", **kwargs)

    assert_turns_system(chat_fun)
    assert_turns_existing(chat_fun)


@pytest.mark.vcr
def test_openai_tool_variations():
    def chat_fun(**kwargs):
        return ChatOpenAICompletions(model="gpt-5.4", **kwargs)

    assert_tools_simple(chat_fun)
    assert_tools_simple_stream_content(chat_fun)
    assert_tools_parallel(chat_fun)
    assert_tools_sequential(chat_fun, total_calls=6)


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_openai_tool_variations_async():
    def chat_fun(**kwargs):
        return ChatOpenAICompletions(model="gpt-5.4", **kwargs)

    await assert_tools_async(chat_fun)


@pytest.mark.vcr
def test_data_extraction():
    def chat_fun(**kwargs):
        return ChatOpenAICompletions(model="gpt-5.4", **kwargs)

    assert_data_extraction(chat_fun)


@pytest.mark.vcr
def test_openai_images():
    def chat_fun(**kwargs):
        return ChatOpenAICompletions(model="gpt-5.4", **kwargs)

    assert_images_inline(chat_fun)
    assert_images_remote(chat_fun)


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_openai_logprobs():
    chat = ChatOpenAICompletions(model="gpt-5.4")
    chat.set_model_params(log_probs=True)

    pieces = []
    async for x in await chat.stream_async("Hi"):
        pieces.append(x)

    turn = chat.get_last_turn()
    assert turn is not None
    assert turn.completion is not None
    assert turn.completion.choices[0].logprobs is not None
    logprobs = turn.completion.choices[0].logprobs.content
    assert logprobs is not None
    assert len(logprobs) == len(pieces)


@pytest.mark.vcr
def test_openai_pdf():
    def chat_fun(**kwargs):
        return ChatOpenAICompletions(model="gpt-5.4", **kwargs)

    assert_pdf_local(chat_fun)


@pytest.mark.vcr
def test_openai_audio_input():
    # Audio input on Chat Completions requires an audio-capable model.
    assert_audio_local(lambda: ChatOpenAICompletions(model="gpt-audio-mini"))


# No document counterpart here: OpenAI's own endpoint 400s on any non-PDF
# `file_data`, and the compatible backends that may accept one aren't
# recordable. `test_completions_document_passes_mime_type_through` covers the
# serialization instead.
@pytest.mark.vcr
def test_openai_completions_pdf_url():
    def chat_fun(**kwargs):
        return ChatOpenAICompletions(model="gpt-5.4", **kwargs)

    assert_pdf_remote(chat_fun)


def test_openai_custom_http_client():
    ChatOpenAICompletions(kwargs={"http_client": httpx.AsyncClient()})


@pytest.mark.vcr
def test_openai_list_models():
    assert_list_models(ChatOpenAICompletions)


def test_stream_content_extracts_reasoning_content():
    provider = OpenAICompletionsProvider()

    class FakeDelta:
        def __init__(self, reasoning_content=None, content=None):
            self.reasoning_content = reasoning_content
            self.content = content

    class FakeChoice:
        def __init__(self, delta):
            self.delta = delta

    class FakeChunk:
        def __init__(self, choices):
            self.choices = choices

    chunk = FakeChunk([FakeChoice(FakeDelta(reasoning_content="think"))])
    result = provider.stream_content(chunk, None)
    assert result == [ContentThinkingDelta(thinking="think")]

    chunk = FakeChunk([FakeChoice(FakeDelta(content="hello"))])
    result = provider.stream_content(chunk, None)
    assert result == [ContentText(text="hello")]


def test_stream_content_empty_reasoning_keeps_text():
    """Some backends send `reasoning_content: ""` alongside the text of a chunk."""
    provider = OpenAICompletionsProvider()

    def chunk(**delta):
        return ChatCompletionChunk.model_validate(
            {
                "id": "1",
                "object": "chat.completion.chunk",
                "created": 0,
                "model": "test",
                "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
            }
        )

    result = provider.stream_content(chunk(content="Hello", reasoning_content=""), None)
    assert result == [ContentText(text="Hello")]

    result = provider.stream_content(chunk(content="Hello", reasoning=""), None)
    assert result == [ContentText(text="Hello")]

    # A chunk with neither reasoning nor text adds nothing.
    assert provider.stream_content(chunk(reasoning_content=""), None) == []


def test_response_as_turn_extracts_reasoning_content():
    from unittest.mock import Mock

    completion = Mock()
    message = Mock()
    message.reasoning = None
    message.reasoning_content = "Let me think..."
    message.content = "The answer is 42."
    message.audio = None
    message.tool_calls = None
    completion.choices = [Mock(message=message, finish_reason="stop")]

    turn = OpenAICompletionsProvider._response_as_turn(completion, has_data_model=False)
    assert len(turn.contents) == 2
    assert isinstance(turn.contents[0], ContentThinking)
    assert turn.contents[0].thinking == "Let me think..."
    assert isinstance(turn.contents[1], ContentText)
    assert turn.contents[1].text == "The answer is 42."


def test_stream_content_extracts_reasoning_field():
    """Ollama (e.g. qwen3) returns thinking in a `reasoning` field (#981)."""
    provider = OpenAICompletionsProvider()

    class FakeDelta:
        def __init__(self, reasoning=None, reasoning_content=None, content=None):
            self.reasoning = reasoning
            self.reasoning_content = reasoning_content
            self.content = content

    class FakeChoice:
        def __init__(self, delta):
            self.delta = delta

    class FakeChunk:
        def __init__(self, choices):
            self.choices = choices

    chunk = FakeChunk([FakeChoice(FakeDelta(reasoning="think"))])
    result = provider.stream_content(chunk, None)
    assert result == [ContentThinkingDelta(thinking="think")]


def test_response_as_turn_extracts_reasoning_field():
    """Ollama (e.g. qwen3) returns thinking in a `reasoning` field (#981)."""
    from unittest.mock import Mock

    completion = Mock()
    message = Mock()
    message.reasoning = "Let me think..."
    message.reasoning_content = None
    message.content = "The answer is 42."
    message.audio = None
    message.tool_calls = None
    completion.choices = [Mock(message=message, finish_reason="stop")]

    turn = OpenAICompletionsProvider._response_as_turn(completion, has_data_model=False)
    assert len(turn.contents) == 2
    assert isinstance(turn.contents[0], ContentThinking)
    assert turn.contents[0].thinking == "Let me think..."
    assert isinstance(turn.contents[1], ContentText)
    assert turn.contents[1].text == "The answer is 42."


def test_turns_as_inputs_drops_thinking_by_default():
    provider = OpenAICompletionsProvider()

    turn = AssistantTurn(
        [
            ContentThinking(thinking="Let me think..."),
            ContentText(text="The answer is 42."),
        ]
    )
    result = provider._turns_as_inputs([turn])
    assert len(result) == 1
    msg = result[0]
    assert msg["role"] == "assistant"
    assert "reasoning_content" not in msg
    assert msg["content"] == [{"type": "text", "text": "The answer is 42."}]


def test_turns_as_inputs_preserves_thinking_when_enabled():
    provider = OpenAICompletionsProvider(preserve_thinking=True)

    turn = AssistantTurn(
        [
            ContentThinking(thinking="Let me think..."),
            ContentText(text="The answer is 42."),
        ]
    )
    result = provider._turns_as_inputs([turn])
    assert len(result) == 1
    msg = result[0]
    assert msg["role"] == "assistant"
    assert msg["reasoning_content"] == "Let me think..."
    assert msg["content"] == [{"type": "text", "text": "The answer is 42."}]


def test_response_as_turn_treats_empty_content_as_none():
    """Databricks returns content: '' for tool-only turns (#932 in ellmer)."""
    from unittest.mock import Mock

    mock_func = Mock(arguments="{}")
    mock_func.name = "fn"

    completion = Mock()
    message = Mock()
    message.reasoning = None
    message.reasoning_content = None
    message.content = ""
    message.audio = None
    message.tool_calls = [Mock(type="function", id="call_1", function=mock_func)]
    completion.choices = [Mock(message=message, finish_reason="stop")]

    turn = OpenAICompletionsProvider._response_as_turn(completion, has_data_model=False)
    assert not any(isinstance(c, ContentText) for c in turn.contents)
    assert len(turn.contents) == 1
    assert isinstance(turn.contents[0], ContentToolRequest)


def test_turns_as_inputs_drops_empty_content_text():
    """Empty ContentText (via model_construct) should be filtered during serialization."""
    provider = OpenAICompletionsProvider()

    # model_construct bypasses __init__, so text stays as ""
    turn = AssistantTurn([ContentText.model_construct(text="")])
    result = provider._turns_as_inputs([turn])
    assert len(result) == 1
    assert "content" not in result[0]

    turn = AssistantTurn(
        [ContentText.model_construct(text=""), ContentText(text="Hello")]
    )
    result = provider._turns_as_inputs([turn])
    assert result[0]["content"] == [{"type": "text", "text": "Hello"}]


def test_completions_audio_input_serializes():
    provider = OpenAICompletionsProvider(model="gpt-4o-audio-preview")
    turn = UserTurn([ContentAudio(data=b"\x00\x01\x02", mime_type="audio/wav")])
    msgs = provider._turns_as_inputs([turn])
    part = msgs[-1]["content"][0]
    assert part["type"] == "input_audio"
    assert part["input_audio"]["format"] == "wav"
    import base64

    assert part["input_audio"]["data"] == base64.b64encode(b"\x00\x01\x02").decode(
        "utf-8"
    )


def test_completions_audio_input_unsupported_format_raises():
    provider = OpenAICompletionsProvider(model="gpt-4o-audio-preview")
    turn = UserTurn([ContentAudio(data=b"\x00\x01", mime_type="audio/flac")])
    with pytest.raises(ValueError, match="only accepts wav or mp3"):
        provider._turns_as_inputs([turn])


def test_response_as_turn_surfaces_audio_transcript():
    """
    ChatCompletionAudio has no format/mime field, so chatlas can't yet
    represent the audio bytes -- but the transcript is plain text and should
    still show up rather than yielding an empty turn.
    """
    from unittest.mock import Mock

    completion = Mock()
    message = Mock()
    message.reasoning = None
    message.reasoning_content = None
    message.content = None
    message.tool_calls = None
    message.audio = Mock(transcript="Hello there.")
    completion.choices = [Mock(message=message, finish_reason="stop")]

    turn = OpenAICompletionsProvider._response_as_turn(completion, has_data_model=False)
    assert len(turn.contents) == 1
    assert isinstance(turn.contents[0], ContentText)
    assert turn.contents[0].text == "Hello there."


@pytest.mark.parametrize("detail", ["low", "high"])
def test_turns_as_inputs_inline_image_includes_non_default_detail(detail):
    provider = OpenAICompletionsProvider()
    turn = UserTurn(
        [ContentImageInline(image_content_type="image/png", data="abcd", detail=detail)]
    )
    result = provider._turns_as_inputs([turn])
    part = result[0]["content"][0]
    assert part == {
        "type": "image_url",
        "image_url": {"url": "data:image/png;base64,abcd", "detail": detail},
    }


def test_turns_as_inputs_inline_image_omits_default_detail():
    provider = OpenAICompletionsProvider()
    turn = UserTurn([ContentImageInline(image_content_type="image/png", data="abcd")])
    result = provider._turns_as_inputs([turn])
    part = result[0]["content"][0]
    assert part == {
        "type": "image_url",
        "image_url": {"url": "data:image/png;base64,abcd"},
    }


def test_completions_uploaded_document_serializes():
    provider = OpenAICompletionsProvider()
    turn = UserTurn(
        [ContentUploaded(id="file_1", mime_type="application/pdf", provider="openai")]
    )
    msgs = provider._turns_as_inputs([turn])
    part = msgs[-1]["content"][0]
    assert part["type"] == "file"
    assert part["file"]["file_id"] == "file_1"


def test_completions_uploaded_image_raises():
    provider = OpenAICompletionsProvider()
    turn = UserTurn(
        [ContentUploaded(id="img_1", mime_type="image/png", provider="openai")]
    )
    with pytest.raises(ValueError, match="Chat Completions API"):
        provider._turns_as_inputs([turn])


def test_completions_uploaded_wrong_provider_raises():
    provider = OpenAICompletionsProvider()
    turn = UserTurn(
        [ContentUploaded(id="x", mime_type="application/pdf", provider="anthropic")]
    )
    with pytest.raises(ValueError, match="uploaded to provider 'anthropic'"):
        provider._turns_as_inputs([turn])


def test_completions_pdf_downloads_bytes_when_only_url_set(monkeypatch):
    raw = b"%PDF-1.4"
    monkeypatch.setattr("chatlas._content_file.download_bytes", lambda url: raw)

    provider = OpenAICompletionsProvider()
    turn = UserTurn([ContentPDF(filename="a.pdf", url="https://example.com/a.pdf")])
    msgs = provider._turns_as_inputs([turn])
    part = msgs[-1]["content"][0]
    assert part["file"]["file_data"] == (
        f"data:application/pdf;base64,{base64.b64encode(raw).decode('utf-8')}"
    )


@pytest.mark.parametrize(
    "mime_type",
    [
        "text/plain",
        "text/csv",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ],
)
def test_completions_document_passes_mime_type_through(mime_type):
    """The document's own MIME type goes out untouched.

    OpenAI's endpoint only accepts `application/pdf` here and 400s on the rest,
    but this provider backs a dozen OpenAI-compatible services with differing
    file support, so the decision belongs to whichever backend is configured.
    """
    provider = OpenAICompletionsProvider()
    turn = UserTurn([ContentDocument(data=b"x", filename="a.dat", mime_type=mime_type)])
    msgs = provider._turns_as_inputs([turn])
    part = msgs[-1]["content"][0]
    assert part["type"] == "file"
    assert part["file"]["filename"] == "a.dat"
    assert part["file"]["file_data"] == (
        f"data:{mime_type};base64,{base64.b64encode(b'x').decode('utf-8')}"
    )


def test_completions_rejects_heic_images():
    provider = OpenAICompletionsProvider()
    turn = UserTurn([ContentImageInline(image_content_type="image/heic", data="abcd")])
    with pytest.raises(ValueError, match="image/heic"):
        provider._turns_as_inputs([turn])


def test_turns_as_inputs_empty_text_with_tool_request():
    """Empty ContentText is stripped but tool requests are preserved."""
    provider = OpenAICompletionsProvider()

    turn = AssistantTurn(
        [
            ContentText.model_construct(text=""),
            ContentToolRequest(id="call_1", name="fn", arguments={}),
        ]
    )
    result = provider._turns_as_inputs([turn])
    assert len(result) == 1
    assert result[0]["role"] == "assistant"
    assert "content" not in result[0]
    assert len(result[0]["tool_calls"]) == 1


def truncated_structured_completion() -> "ChatCompletion":
    """A structured-output response cut short by the token limit (gh-315)."""
    return ChatCompletion.construct(
        id="c1",
        object="chat.completion",
        created=0,
        model="gpt-4.1-nano",
        choices=[
            {
                "index": 0,
                "finish_reason": "length",
                "message": {
                    "role": "assistant",
                    "content": '{"comments": [{"body": "trunc',
                },
            }
        ],
    )


def test_openai_completions_truncated_structured_output_errors_helpfully():
    with pytest.raises(ValueError, match="max_tokens"):
        OpenAICompletionsProvider._response_as_turn(
            truncated_structured_completion(), has_data_model=True
        )


def test_openai_completions_truncated_plain_text_still_returns_a_turn():
    turn = OpenAICompletionsProvider._response_as_turn(
        truncated_structured_completion(), has_data_model=False
    )

    assert turn.text == '{"comments": [{"body": "trunc'
    assert turn.finish_reason == "max_tokens"


class _Person(BaseModel):
    name: str
    age: Optional[int] = None


def _structured_request_args(provider: OpenAICompletionsProvider):
    return provider._chat_perform_args(
        stream=False,
        turns=[],
        tools={},
        data_model=_Person,
        model=Model(name="gpt-4.1"),
    )


def test_strict_mode_is_off_by_default():
    # Strict mode (constrained decoding) is an OpenAI implementation detail,
    # so the generic provider must not send it: backends that do prompt-based
    # structured output would read the schema the standard way, and unknown
    # `strict` flags can break them outright (ellmer#1135).
    provider = OpenAICompletionsProvider(api_key="fake")
    args = _structured_request_args(provider)
    json_schema = args["response_format"]["json_schema"]  # type: ignore
    assert "strict" not in json_schema


def test_strict_mode_opt_in():
    provider = OpenAICompletionsProvider(api_key="fake", strict=True)
    args = _structured_request_args(provider)
    json_schema = args["response_format"]["json_schema"]  # type: ignore
    assert json_schema["strict"] is True


def test_chat_openai_completions_strict_auto_detects_from_base_url():
    assert ChatOpenAICompletions(api_key="fake").provider._strict is True
    assert (
        ChatOpenAICompletions(
            api_key="fake", base_url="http://localhost:8000/v1"
        ).provider._strict
        is False
    )
    # An explicit value always wins over auto-detection
    assert (
        ChatOpenAICompletions(
            api_key="fake", base_url="http://localhost:8000/v1", strict=True
        ).provider._strict
        is True
    )
    assert ChatOpenAICompletions(api_key="fake", strict=False).provider._strict is False


def test_chat_openai_completions_base_url_defaults_to_env_var(monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", "http://localhost:8000/v1/")
    chat = ChatOpenAICompletions(api_key="fake")
    provider = cast(OpenAICompletionsProvider, chat.provider)

    assert str(provider._client.base_url) == "http://localhost:8000/v1/"
    # Strict mode auto-detection follows the resolved URL
    assert provider._strict is False

    chat = ChatOpenAICompletions(api_key="fake", base_url="https://api.openai.com/v1")
    provider = cast(OpenAICompletionsProvider, chat.provider)
    assert str(provider._client.base_url) == "https://api.openai.com/v1/"
    assert provider._strict is True

    chat = ChatOpenAICompletions(
        api_key="fake", kwargs={"base_url": "https://api.openai.com/v1"}
    )
    provider = cast(OpenAICompletionsProvider, chat.provider)
    assert str(provider._client.base_url) == "https://api.openai.com/v1/"
    assert provider._strict is True


def test_strict_defaults_are_set_per_provider():
    from chatlas import ChatGroq, ChatHuggingFace, ChatOpenRouter, ChatPortkey

    # Providers known to support OpenAI's strict mode opt in
    assert ChatGroq(api_key="fake").provider._strict is True
    # Other OpenAI-compatible providers default to standard JSON Schema
    assert ChatOpenRouter(api_key="fake").provider._strict is False
    assert ChatPortkey(api_key="fake").provider._strict is False
    assert ChatHuggingFace(api_key="fake").provider._strict is False
    # ... but can opt in
    assert ChatOpenRouter(api_key="fake", strict=True).provider._strict is True
    assert ChatPortkey(api_key="fake", strict=True).provider._strict is True
    assert ChatHuggingFace(api_key="fake", strict=True).provider._strict is True


def test_azure_completions_opts_into_strict():
    from chatlas._provider_openai_azure import OpenAIAzureCompletionsProvider

    provider = OpenAIAzureCompletionsProvider(
        api_key="fake",
        endpoint="https://example.openai.azure.com",
        deployment_id="test",
        api_version="2024-10-21",
    )
    assert provider._strict is True


def test_tool_results_come_before_the_user_text_of_the_same_turn():
    provider = OpenAICompletionsProvider(api_key="key")
    request = ContentToolRequest(id="call_1", name="get_date", arguments={})
    turns = [
        UserTurn("What year is it?"),
        AssistantTurn([request]),
        UserTurn(
            [
                ContentToolResult(value="2001", request=request),
                ContentText(text="try again"),
            ]
        ),
    ]

    inputs = provider._turns_as_inputs(turns)

    assert [x["role"] for x in inputs] == ["user", "assistant", "tool", "user"]
    assert inputs[2]["tool_call_id"] == "call_1"


def test_load_tool_request_args_error_names_the_arguments():
    from chatlas._provider_openai_completions import load_tool_request_args

    with pytest.raises(ValueError) as excinfo:
        load_tool_request_args('{"city": "Paris"', "get_weather")

    message = str(excinfo.value)
    assert "(get_weather)" in message
    assert '\'{"city": "Paris"\'' in message
    assert "{args}" not in message
    assert 'input arguments: \'{"city": "Paris"\'. This can happen' in message


def test_model_length_finish_reason_warns_about_the_context_window():
    completion = ChatCompletion.construct(
        id="x",
        choices=[
            {
                "index": 0,
                "finish_reason": "model_length",
                "message": {"role": "assistant", "content": "partial"},
            }
        ],
    )
    provider = OpenAICompletionsProvider(api_key="key")

    turn = provider.value_turn(completion, has_data_model=False)
    assert turn.finish_reason == "context_window"

    with pytest.raises(ValueError, match="context window"):
        provider.value_turn(completion, has_data_model=True)


def test_value_tokens_handles_a_still_streaming_dict_completion():
    # Telemetry reads token usage from the raw dict `stream_merge_chunks()`
    # accumulates into, before `stream_turn()` parses it into a `ChatCompletion`.
    provider = OpenAICompletionsProvider(api_key="key")
    completion = {
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "total_tokens": 15,
            "prompt_tokens_details": {"cached_tokens": 3},
            "completion_tokens_details": {"reasoning_tokens": 2},
        }
    }

    assert provider.value_tokens(completion) == (7, 5, 3)
    assert provider.value_reasoning_tokens(completion) == 2


def test_value_tokens_handles_a_parsed_object_completion():
    provider = OpenAICompletionsProvider(api_key="key")
    completion = ChatCompletion.model_validate(
        {
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "created": 0,
            "model": "m",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "hi"},
                }
            ],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "total_tokens": 15,
                "prompt_tokens_details": {"cached_tokens": 3},
                "completion_tokens_details": {"reasoning_tokens": 2},
            },
        }
    )

    assert provider.value_tokens(completion) == (7, 5, 3)
    assert provider.value_reasoning_tokens(completion) == 2


def test_value_tokens_handles_groqs_x_groq_usage_in_both_shapes():
    provider = OpenAICompletionsProvider(api_key="key")
    x_groq_usage = {"prompt_tokens": 4, "completion_tokens": 2}

    dict_completion = {"usage": None, "x_groq": {"usage": x_groq_usage}}
    assert provider.value_tokens(dict_completion) == (4, 2, 0)

    class FakeGroqCompletion:
        usage = None
        x_groq = {"usage": x_groq_usage}

    assert provider.value_tokens(FakeGroqCompletion()) == (4, 2, 0)


def test_value_tokens_ignores_metadata_only_x_groq_when_usage_present():
    # Groq can return top-level `usage` alongside an `x_groq` with no usage.
    provider = OpenAICompletionsProvider(api_key="key")
    completion = {
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "total_tokens": 15,
        },
        "x_groq": {"id": "req_123"},
    }

    assert provider.value_tokens(completion) == (10, 5, 0)


def test_structured_text_beside_tool_call_stays_text():
    completion = ChatCompletion.construct(
        id="c1",
        object="chat.completion",
        created=0,
        model="deepseek-chat",
        choices=[
            {
                "index": 0,
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": "I'll look that up for you.",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "get_temp",
                                "arguments": '{"city": "Paris"}',
                            },
                        }
                    ],
                },
            }
        ],
    )
    turn = OpenAICompletionsProvider._response_as_turn(completion, has_data_model=True)
    assert [type(c) for c in turn.contents] == [ContentText, ContentToolRequest]
    assert turn.text == "I'll look that up for you."


def test_tools_are_sent_with_structured_output():
    def get_temp(city: str) -> int:
        """Get the temperature for a city."""
        return 21

    provider = OpenAICompletionsProvider(api_key="fake")
    args = provider._chat_perform_args(
        stream=False,
        turns=[],
        tools={"get_temp": Tool.from_func(get_temp)},
        data_model=_Person,
        model=Model(name="test"),
    )
    assert "tools" in args
    assert "response_format" in args


def test_seed_does_not_override_model_params_or_request_kwargs():
    chat = ChatOpenAICompletions(api_key="fake", model="gpt-4.1", seed=1)
    provider = chat.provider
    assert isinstance(provider, OpenAICompletionsProvider)

    def sent_seed(kwargs=None):
        args = provider._chat_perform_args(
            stream=False,
            turns=[],
            tools={},
            kwargs=chat._collect_all_kwargs(kwargs),
            model=chat.get_model_object(),
        )
        return args.get("seed")

    # The constructor's seed is used when nothing else sets one
    assert sent_seed() == 1

    chat.set_model_params(seed=42)
    assert sent_seed() == 42
    assert sent_seed({"seed": 7}) == 7
