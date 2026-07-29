import base64
import warnings
from typing import cast

import httpx
import pytest
from chatlas import AssistantTurn, ChatOpenAI, UserTurn, tool_web_search
from chatlas._content import (
    ContentDocument,
    ContentImageInline,
    ContentJson,
    ContentPDF,
    ContentToolRequest,
    ContentUploaded,
    WebSource,
)
from chatlas._model import Model
from chatlas._provider_bedrock import BedrockResponsesProvider
from chatlas._provider_openai import OpenAIProvider, as_input_param
from chatlas import ChatOpenAI, tool_web_search
from chatlas._content import ContentUploaded, ContentVideoUrl
from chatlas._provider_openai import as_input_param
from chatlas._provider_openai import (
    normalize_finish_reason as openai_normalize_finish_reason,
)
from chatlas._tokens import get_token_cost
from chatlas.types import ContentCitation, ContentText, ContentToolRequestSearch
from openai.types.responses import (
    Response,
    ResponseOutputMessage,
    ResponseOutputText,
    ResponseOutputTextAnnotationAddedEvent,
    ResponseRefusalDeltaEvent,
    ResponseUsage,
)
from openai.types.responses.response_output_text_annotation_added_event import (
    AnnotationURLCitation,
)

from .conftest import (
    assert_data_extraction,
    assert_document_local,
    assert_document_local_docx,
    assert_images_inline,
    assert_images_remote,
    assert_list_models,
    assert_pdf_local,
    assert_pdf_remote,
    assert_tool_web_search,
    assert_tools_async,
    assert_tools_parallel,
    assert_tools_sequential,
    assert_tools_simple,
    assert_tools_simple_stream_content,
    assert_turns_existing,
    assert_turns_system,
)


def test_normalize_finish_reason_completed():
    assert openai_normalize_finish_reason("completed") == "success"


def test_normalize_finish_reason_incomplete_max_tokens():
    assert (
        openai_normalize_finish_reason("incomplete", "max_output_tokens")
        == "max_tokens"
    )


def test_normalize_finish_reason_incomplete_content_filter():
    assert (
        openai_normalize_finish_reason("incomplete", "content_filter")
        == "content_filter"
    )


def test_normalize_finish_reason_incomplete_unknown_reason():
    assert (
        openai_normalize_finish_reason("incomplete", "some_other_reason")
        == "some_other_reason"
    )


def test_normalize_finish_reason_incomplete_no_reason():
    assert openai_normalize_finish_reason("incomplete", None) == "incomplete"


def test_normalize_finish_reason_passes_through_unknown_status():
    assert openai_normalize_finish_reason("failed") == "failed"
    assert openai_normalize_finish_reason("cancelled") == "cancelled"


def test_normalize_finish_reason_handles_none():
    assert openai_normalize_finish_reason(None) is None


def test_stream_content_handles_url_citation_model():
    provider = OpenAIProvider(api_key="test")
    annotation = AnnotationURLCitation(
        type="url_citation",
        url="https://example.com",
        title="Example",
        start_index=0,
        end_index=1,
    )
    chunk = ResponseOutputTextAnnotationAddedEvent(
        type="response.output_text.annotation.added",
        annotation=annotation,
        annotation_index=0,
        content_index=0,
        item_id="msg_123",
        output_index=0,
        sequence_number=1,
    )

    contents = provider.stream_content(chunk, completion=None)

    assert len(contents) == 1
    citation = contents[0]
    assert isinstance(citation, ContentCitation)
    assert isinstance(citation.source, WebSource)
    assert citation.source.url == "https://example.com"
    assert citation.extra == annotation.model_dump()


def test_openai_uploaded_serializes_to_input_file():
    c = ContentUploaded(id="file_abc", mime_type="application/pdf", provider="openai")
    param = as_input_param(c, role="user")
    part = param["content"][0]
    assert part["type"] == "input_file"
    assert part["file_id"] == "file_abc"


def test_openai_uploaded_image_serializes_to_input_image():
    c = ContentUploaded(id="file_img", mime_type="image/png", provider="openai")
    param = as_input_param(c, role="user")
    part = param["content"][0]
    assert part["type"] == "input_image"
    assert part["file_id"] == "file_img"


def test_openai_uploaded_wrong_provider_raises():
    c = ContentUploaded(id="x", mime_type="application/pdf", provider="anthropic")
    with pytest.raises(ValueError, match="uploaded to provider 'anthropic'"):
        as_input_param(c, role="user")


def test_openai_video_raises_clear_error():
    c = ContentVideoUrl(url="https://www.youtube.com/watch?v=9hE5-98ZeCg")
    with pytest.raises(
        NotImplementedError, match="Video input isn't supported by OpenAI"
    ):
        as_input_param(c, role="user")


def test_openai_pdf_with_url_uses_file_url_without_downloading():
    c = ContentPDF(filename="a.pdf", url="https://example.com/a.pdf")
    param = as_input_param(c, role="user")
    part = param["content"][0]
    assert part["type"] == "input_file"
    assert part["file_url"] == "https://example.com/a.pdf"
    assert "file_data" not in part
    # The API rejects `filename` and `file_url` together.
    assert "filename" not in part


def test_openai_pdf_with_data_uses_file_data():
    c = ContentPDF(data=b"%PDF-1.4", filename="a.pdf")
    param = as_input_param(c, role="user")
    part = param["content"][0]
    assert part["type"] == "input_file"
    assert part["file_data"] == (
        f"data:application/pdf;base64,{base64.b64encode(b'%PDF-1.4').decode('utf-8')}"
    )


def test_openai_document_with_url_uses_file_url_without_downloading():
    c = ContentDocument(
        filename="notes.txt",
        mime_type="text/plain",
        url="https://example.com/notes.txt",
    )
    param = as_input_param(c, role="user")
    part = param["content"][0]
    assert part["type"] == "input_file"
    assert part["file_url"] == "https://example.com/notes.txt"
    assert "file_data" not in part
    assert "filename" not in part


def test_openai_document_with_data_uses_file_data():
    c = ContentDocument(data=b"hello", filename="notes.txt", mime_type="text/plain")
    param = as_input_param(c, role="user")
    part = param["content"][0]
    assert part["type"] == "input_file"
    assert part["file_data"] == (
        f"data:text/plain;base64,{base64.b64encode(b'hello').decode('utf-8')}"
    )


@pytest.mark.parametrize("detail", ["low", "high", "auto"])
def test_openai_inline_image_forwards_detail(detail):
    c = ContentImageInline(image_content_type="image/png", data="abcd", detail=detail)
    param = as_input_param(c, role="user")
    part = param["content"][0]
    assert part["type"] == "input_image"
    assert part["image_url"] == "data:image/png;base64,abcd"
    assert part["detail"] == detail


def test_openai_rejects_heic_images():
    c = ContentImageInline(image_content_type="image/heic", data="abcd")
    with pytest.raises(ValueError, match="image/heic"):
        as_input_param(c, role="user")


def test_openai_rejects_heif_images():
    c = ContentImageInline(image_content_type="image/heif", data="abcd")
    with pytest.raises(ValueError, match="image/heif"):
        as_input_param(c, role="user")


def test_all_message_input_items_carry_type_message():
    # `type` is optional in the Responses schema and OpenAI infers it, but
    # some OpenAI-compatible servers (e.g. llama.cpp) only infer it for
    # system/developer/user items and reject assistant items without it,
    # which is terminal for any multi-turn conversation. Setting it
    # explicitly is a no-op against OpenAI (ellmer#1153).
    chat = ChatOpenAI()
    turns = [
        UserTurn(
            [
                ContentText(text="hi"),
                ContentPDF(filename="a.pdf", url="https://example.com/a.pdf"),
            ]
        ),
        AssistantTurn("hello"),
        UserTurn("again"),
    ]
    inputs = chat.provider._turns_as_inputs(turns)

    messages = [item for item in inputs if item.get("role") is not None]
    assert len(messages) == 4
    assert all(item["type"] == "message" for item in messages)


def test_replayed_assistant_messages_carry_no_id():
    # chatlas used to synthesize a placeholder id for every replayed assistant
    # message purely to satisfy ResponseOutputMessageParam's Required fields.
    # The API doesn't need one, and backends that reject duplicate item ids
    # (e.g. bedrock-mantle) 400 as soon as a conversation has two assistant
    # turns. Omitting it is what ellmer does too.
    chat = ChatOpenAI()
    turns = [
        UserTurn("hi"),
        AssistantTurn("first"),
        UserTurn("again"),
        AssistantTurn("second"),
    ]
    inputs = chat.provider._turns_as_inputs(turns)

    assistant_msgs = [
        item
        for item in inputs
        if item.get("type") == "message" and item.get("role") == "assistant"
    ]
    assert len(assistant_msgs) == 2
    assert all("id" not in item for item in assistant_msgs)


@pytest.mark.vcr
def test_openai_simple_request():
    chat = ChatOpenAI(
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


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_openai_simple_streaming_request():
    chat = ChatOpenAI(
        model="gpt-5.4",
        system_prompt="Be as terse as possible; no punctuation",
    )
    res = []
    async for x in await chat.stream_async("What is 1 + 1?"):
        res.append(x)
    assert "2" in "".join(res)
    turn = chat.get_last_turn()
    assert turn is not None


@pytest.mark.vcr
def test_openai_respects_turns_interface():
    def chat_fun(**kwargs):
        return ChatOpenAI(model="gpt-5.4", **kwargs)

    assert_turns_system(chat_fun)
    assert_turns_existing(chat_fun)


@pytest.mark.vcr
def test_openai_tool_variations():
    def chat_fun(**kwargs):
        return ChatOpenAI(model="gpt-5.4", **kwargs)

    assert_tools_simple(chat_fun)
    assert_tools_simple_stream_content(chat_fun)
    assert_tools_parallel(chat_fun)
    assert_tools_sequential(chat_fun, total_calls=6)


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_openai_tool_variations_async():
    def chat_fun(**kwargs):
        return ChatOpenAI(model="gpt-5.4", **kwargs)

    await assert_tools_async(chat_fun)


@pytest.mark.vcr
def test_data_extraction():
    def chat_fun(**kwargs):
        return ChatOpenAI(model="gpt-5.4", **kwargs)

    assert_data_extraction(chat_fun)


@pytest.mark.vcr
def test_openai_web_search():
    def chat_fun(**kwargs):
        return ChatOpenAI(model="gpt-4.1", **kwargs)

    chat = assert_tool_web_search(
        chat_fun,
        tool_web_search(),
        hint="The CRAN archive page has this info.",
    )

    # Citations should be ContentCitation items in the turn contents
    cites = [
        c
        for turn in chat.get_turns()
        for c in turn.contents
        if isinstance(c, ContentCitation)
    ]
    assert cites, "expected ContentCitation items in turn contents"
    assert all(c.source and c.source.url for c in cites)

    for turn in chat.get_turns():
        answer = "".join(c.text for c in turn.contents if isinstance(c, ContentText))
        for c in turn.contents:
            if not isinstance(c, ContentCitation):
                continue
            assert c.extra is not None
            marker = answer[c.extra["start_index"] : c.extra["end_index"]]
            assert marker.startswith("([")
            assert c.source is not None
            assert f"]({c.source.url})" in marker
            assert c.grounded_span is None


@pytest.mark.vcr
def test_openai_web_search_streaming():
    chat = ChatOpenAI(model="gpt-4.1")
    chat.register_tool(tool_web_search())
    items = list(
        chat.stream(
            "When was ggplot2 1.0.0 released to CRAN? Answer in YYYY-MM-DD format. The CRAN archive page has this info.",
            content="all",
        )
    )
    citations = [x for x in items if isinstance(x, ContentCitation)]
    assert citations
    assert all(c.source and c.source.url for c in citations)
    assert all(c.grounded_span is None for c in citations)
    assert all(c.extra is not None for c in citations)
    # interleaved: at least one citation arrives before the last item in the stream
    cite_idx = [i for i, x in enumerate(items) if isinstance(x, ContentCitation)]
    assert cite_idx and min(cite_idx) < len(items) - 1
    assert any(isinstance(x, ContentToolRequestSearch) for x in items)


@pytest.mark.vcr
def test_openai_images():
    def chat_fun(**kwargs):
        return ChatOpenAI(model="gpt-5.4", **kwargs)

    assert_images_inline(chat_fun)
    assert_images_remote(chat_fun)


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_openai_logprobs():
    chat = ChatOpenAI(model="gpt-5.4")
    chat.set_model_params(log_probs=True)

    pieces = []
    async for x in await chat.stream_async("Hi"):
        pieces.append(x)

    turn = chat.get_last_turn()
    assert turn is not None
    assert turn.completion is not None
    output = turn.completion.output[0]
    assert isinstance(output, ResponseOutputMessage)
    content = output.content[0]
    assert isinstance(content, ResponseOutputText)
    logprobs = content.logprobs
    assert logprobs is not None
    assert len(logprobs) == len(pieces)


@pytest.mark.vcr
def test_openai_pdf():
    def chat_fun(**kwargs):
        return ChatOpenAI(model="gpt-5.4", **kwargs)

    assert_pdf_local(chat_fun)


@pytest.mark.vcr
def test_openai_pdf_url():
    def chat_fun(**kwargs):
        return ChatOpenAI(model="gpt-5.4", **kwargs)

    assert_pdf_remote(chat_fun)


@pytest.mark.vcr
def test_openai_document():
    def chat_fun(**kwargs):
        return ChatOpenAI(model="gpt-5.4", **kwargs)

    assert_document_local(chat_fun)


@pytest.mark.vcr
def test_openai_document_docx():
    def chat_fun(**kwargs):
        return ChatOpenAI(model="gpt-5.4", **kwargs)

    assert_document_local_docx(chat_fun)


@pytest.mark.vcr
def test_openai_token_count_uses_endpoint_and_counts_tools():
    def get_weather(city: str) -> str:
        "Get weather for a city."
        return "sunny"

    chat = ChatOpenAI(model="gpt-5.4")
    without_tool = chat.token_count("What is the weather?")

    chat.register_tool(get_weather)
    with_tool = chat.token_count("What is the weather?")

    assert isinstance(without_tool, int) and without_tool > 0
    assert with_tool > without_tool


def test_openai_custom_http_client():
    ChatOpenAI(kwargs={"http_client": httpx.AsyncClient()})


@pytest.mark.vcr
def test_openai_list_models():
    assert_list_models(ChatOpenAI)


def test_openai_service_tier():
    chat = ChatOpenAI(service_tier="flex")
    assert chat.kwargs_chat.get("service_tier") == "flex"


@pytest.mark.vcr
def test_openai_service_tier_affects_pricing():
    from chatlas._tokens import get_token_cost

    chat = ChatOpenAI(model="gpt-5.4", service_tier="priority")
    chat.chat("What is 1+1?")

    turn = chat.get_last_turn()
    assert turn is not None
    assert turn.tokens is not None
    assert turn.cost is not None

    # Verify that cost was calculated using priority pricing
    tokens = turn.tokens
    priority_cost = get_token_cost("OpenAI", chat.model, tokens, "priority")
    assert priority_cost is not None
    assert turn.cost == priority_cost

    # Verify priority pricing is more expensive than default
    default_cost = get_token_cost("OpenAI", chat.model, tokens, "")
    assert default_cost is not None
    assert turn.cost > default_cost


def test_can_extract_custom_id_from_malformed_json():
    from chatlas._provider_openai_generic import (
        _extract_custom_id,
        _openai_json_fallback,
    )

    # Test _extract_custom_id
    assert _extract_custom_id('{"custom_id": "request-123", ') == "request-123"
    assert _extract_custom_id('{"custom_id":"request-456"}') == "request-456"
    assert _extract_custom_id('{"custom_id" : "request-789" }') == "request-789"
    assert _extract_custom_id("no custom id here") == ""
    assert _extract_custom_id("") == ""

    # Test _openai_json_fallback
    result = _openai_json_fallback('{"custom_id": "request-123", ')
    assert result == {
        "custom_id": "request-123",
        "response": {"status_code": 500},
    }


def test_openai_web_search_call_action_types():
    """Handle non-search web_search_call action types (open_page, find_in_page)."""
    from chatlas._content import ContentToolRequestFetch, ContentToolRequestSearch
    from chatlas._provider_openai import OpenAIProvider

    chat = ChatOpenAI()
    provider = chat.provider
    assert isinstance(provider, OpenAIProvider)

    def make_response(action: dict):
        """Create a minimal Response with a web_search_call output."""
        from openai.types.responses import Response

        return Response.model_validate(
            {
                "id": "resp_1",
                "created_at": 0,
                "model": "gpt-4.1",
                "object": "response",
                "output": [
                    {
                        "id": "ws_1",
                        "type": "web_search_call",
                        "status": "completed",
                        "action": action,
                    }
                ],
                "parallel_tool_calls": True,
                "tool_choice": "auto",
                "tools": [],
            }
        )

    # search action with query
    resp = make_response({"type": "search", "query": "test query"})
    turn = provider._response_as_turn(resp, has_data_model=False)
    assert isinstance(turn.contents[0], ContentToolRequestSearch)
    assert turn.contents[0].query == "test query"

    # search action with only the plural `queries`
    resp = make_response({"type": "search", "queries": ["first", "second"]})
    turn = provider._response_as_turn(resp, has_data_model=False)
    assert isinstance(turn.contents[0], ContentToolRequestSearch)
    assert turn.contents[0].query == "first"

    # open_page is a fetch, not a search
    resp = make_response({"type": "open_page", "url": "https://example.com"})
    turn = provider._response_as_turn(resp, has_data_model=False)
    assert isinstance(turn.contents[0], ContentToolRequestFetch)
    assert turn.contents[0].url == "https://example.com"

    # find_in_page action carries an in-page pattern, not a query
    resp = make_response(
        {"type": "find_in_page", "pattern": "find this", "url": "https://example.com"}
    )
    turn = provider._response_as_turn(resp, has_data_model=False)
    assert isinstance(turn.contents[0], ContentToolRequestSearch)
    assert turn.contents[0].query == "find this"

    # search action without query but with queries
    resp = make_response({"type": "search", "query": "", "queries": ["first query"]})
    turn = provider._response_as_turn(resp, has_data_model=False)
    assert isinstance(turn.contents[0], ContentToolRequestSearch)
    assert turn.contents[0].query == "first query"

    # fallback to "web search" when no useful info
    resp = make_response({"type": "search", "query": ""})
    turn = provider._response_as_turn(resp, has_data_model=False)
    assert isinstance(turn.contents[0], ContentToolRequestSearch)
    assert turn.contents[0].query == "web search"


def test_openai_function_call_finish_reason_is_tool_use():
    """A completed response containing a function_call should normalize to tool_use."""
    from chatlas._provider_openai import OpenAIProvider
    from openai.types.responses import Response

    chat = ChatOpenAI()
    provider = chat.provider
    assert isinstance(provider, OpenAIProvider)

    resp = Response.model_validate(
        {
            "id": "resp_1",
            "created_at": 0,
            "model": "gpt-4.1",
            "object": "response",
            "status": "completed",
            "output": [
                {
                    "id": "fc_1",
                    "type": "function_call",
                    "call_id": "call_1",
                    "name": "get_date",
                    "arguments": "{}",
                }
            ],
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
        }
    )
    turn = provider._response_as_turn(resp, has_data_model=False)
    assert turn.finish_reason == "tool_use"


def test_openai_custom_base_url_warning():
    from chatlas._provider_openai import check_base_url

    with pytest.warns(UserWarning, match="ChatOpenAICompletions"):
        check_base_url("http://localhost:8000/v1")

    with pytest.warns(UserWarning, match="ChatOpenAICompletions"):
        check_base_url("https://my-proxy.example.com/v1")

    # Default URL should not warn
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        check_base_url("https://api.openai.com/v1")


def test_openai_base_url_defaults_to_env_var(monkeypatch):
    from chatlas._provider_openai_generic import resolve_openai_base_url

    monkeypatch.setenv("OPENAI_BASE_URL", "https://gateway.example.com/v1")
    assert resolve_openai_base_url(None, None) == (
        "https://gateway.example.com/v1",
        False,
    )

    # A base_url from the environment doesn't trigger the Responses API warning
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        chat = ChatOpenAI(api_key="fake", model="gpt-5.4")
    provider = cast(OpenAIProvider, chat.provider)
    assert str(provider._client.base_url) == "https://gateway.example.com/v1/"

    # An explicit base_url wins, and is still checked
    with pytest.warns(UserWarning, match="ChatOpenAICompletions"):
        chat = ChatOpenAI(
            api_key="fake", model="gpt-5.4", base_url="https://explicit.example.com/v1"
        )
    provider = cast(OpenAIProvider, chat.provider)
    assert str(provider._client.base_url) == "https://explicit.example.com/v1/"

    monkeypatch.delenv("OPENAI_BASE_URL")
    assert resolve_openai_base_url(None, None) == ("https://api.openai.com/v1", False)

    monkeypatch.setenv("OPENAI_BASE_URL", "")
    assert resolve_openai_base_url(None, None) == ("https://api.openai.com/v1", False)


def test_openai_base_url_from_env_var_is_not_logged(monkeypatch, caplog):
    from chatlas._provider_openai_generic import resolve_openai_base_url

    monkeypatch.setenv("OPENAI_BASE_URL", "https://user:secret@gateway.example.com/v1")
    with caplog.at_level("INFO", logger="chatlas"):
        resolve_openai_base_url(None, None)

    assert "OPENAI_BASE_URL" in caplog.text
    assert "secret" not in caplog.text


def test_openai_kwargs_base_url_outranks_env_var(monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", "https://gateway.example.com/v1")

    with pytest.warns(UserWarning, match="ChatOpenAICompletions"):
        chat = ChatOpenAI(
            api_key="fake",
            model="gpt-5.4",
            kwargs={"base_url": "https://kwargs.example.com/v1"},
        )
    provider = cast(OpenAIProvider, chat.provider)
    assert str(provider._client.base_url) == "https://kwargs.example.com/v1/"


def truncated_structured_response() -> "Response":
    """A structured-output response cut short by the token limit (gh-315)."""
    return Response.construct(
        id="resp_1",
        object="response",
        model="gpt-4.1-nano",
        status="incomplete",
        incomplete_details={"reason": "max_output_tokens"},
        output=[
            {
                "type": "message",
                "id": "m1",
                "role": "assistant",
                "status": "incomplete",
                "content": [
                    {
                        "type": "output_text",
                        "text": '{"comments": [{"body": "trunc',
                        "annotations": [],
                    }
                ],
            }
        ],
    )


def test_openai_truncated_structured_output_errors_helpfully():
    with pytest.raises(ValueError, match="max_tokens"):
        OpenAIProvider._response_as_turn(
            truncated_structured_response(), has_data_model=True
        )


def test_openai_truncated_plain_text_still_returns_a_turn():
    turn = OpenAIProvider._response_as_turn(
        truncated_structured_response(), has_data_model=False
    )

    assert turn.text == '{"comments": [{"body": "trunc'
    assert turn.finish_reason == "max_tokens"


def structured_response(output: list[dict]) -> "Response":
    return Response.construct(
        id="resp_1",
        object="response",
        model="gpt-4.1-nano",
        status="completed",
        output=output,
    )


def output_message(text: str) -> dict:
    return {
        "type": "message",
        "id": "m1",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": text, "annotations": []}],
    }


def refused_response() -> Response:
    message = output_message("")
    message["content"] = [{"type": "refusal", "refusal": "I can't help."}]
    return structured_response([message])


def test_openai_refusal_is_kept_as_text_and_reported_as_content_filter():
    turn = OpenAIProvider._response_as_turn(refused_response(), has_data_model=False)
    assert turn.text == "I can't help."
    assert turn.finish_reason == "content_filter"


def test_openai_refusal_with_a_data_model_reports_the_content_filter():
    with pytest.raises(ValueError, match="content moderation"):
        OpenAIProvider._response_as_turn(refused_response(), has_data_model=True)


def test_openai_streamed_refusal_is_yielded():
    chunk = ResponseRefusalDeltaEvent(
        type="response.refusal.delta",
        delta="I can't help.",
        content_index=0,
        item_id="msg_1",
        output_index=0,
        sequence_number=1,
    )
    contents = OpenAIProvider(api_key="key").stream_content(chunk, None)
    assert [x.text for x in contents if isinstance(x, ContentText)] == ["I can't help."]


def test_structured_text_beside_function_call_stays_text():
    response = structured_response(
        [
            output_message("Let me check."),
            {
                "type": "function_call",
                "id": "fc_1",
                "call_id": "call_1",
                "name": "get_temp",
                "arguments": '{"city": "Paris"}',
            },
        ]
    )
    turn = OpenAIProvider._response_as_turn(response, has_data_model=True)
    assert [type(c) for c in turn.contents] == [ContentText, ContentToolRequest]


def test_structured_json_beside_web_search_is_still_json():
    response = structured_response(
        [
            {
                "type": "web_search_call",
                "id": "ws_1",
                "status": "completed",
                "action": {"type": "search", "query": "weather in Paris"},
            },
            output_message('{"city": "Paris", "temp": 21}'),
        ]
    )
    turn = OpenAIProvider._response_as_turn(response, has_data_model=True)
    assert any(
        isinstance(c, ContentJson) and c.value == {"city": "Paris", "temp": 21}
        for c in turn.contents
    )


def usage_completion(**details) -> Response:
    # 12000 input tokens, of which 4000 are read from the cache.
    usage = ResponseUsage.model_validate(
        {
            "input_tokens": 12000,
            "output_tokens": 100,
            "total_tokens": 12100,
            "input_tokens_details": {
                "cached_tokens": 4000,
                "cache_write_tokens": 0,
                **details,
            },
            "output_tokens_details": {"reasoning_tokens": 0},
        }
    )
    return Response.construct(
        id="resp_1",
        model="gpt-5.6",
        status="completed",
        service_tier="default",
        output=[],
        usage=usage,
    )


def test_openai_cache_writes_count_as_input_tokens():
    provider = OpenAIProvider(api_key="dummy")
    completion = usage_completion(
        cache_write_tokens=7000,
        cache_write_tokens_details={"ttl_30m_tokens": 7000, "ttl_12h_tokens": 0},
    )
    assert provider.value_tokens(completion) == (12000 - 4000, 100, 4000)


@pytest.mark.parametrize(
    "ttl_30m, ttl_12h, billed_input",
    [(7001, 0, 9750.25), (0, 7001, 18501.5), (3000, 4000, 14750)],
)
def test_openai_cache_writes_cost_extra(
    ttl_30m: int, ttl_12h: int, billed_input: float
):
    provider = OpenAIProvider(api_key="dummy")
    completion = usage_completion(
        cache_write_tokens=ttl_30m + ttl_12h,
        cache_write_tokens_details={
            "ttl_30m_tokens": ttl_30m,
            "ttl_12h_tokens": ttl_12h,
        },
    )

    expected = get_token_cost("OpenAI", "gpt-5.6", (billed_input, 100, 4000))
    assert expected is not None
    assert provider.value_cost(
        completion, model=Model(name="gpt-5.6")
    ) == pytest.approx(expected)


def test_openai_cache_writes_without_lifetimes_cost_nothing_extra():
    # Models that don't bill cache writes report them without the lifetime breakdown.
    provider = OpenAIProvider(api_key="dummy")
    completion = usage_completion(cache_write_tokens=7000)

    expected = get_token_cost("OpenAI", "gpt-5.6", (8000, 100, 4000))
    assert provider.value_cost(
        completion, model=Model(name="gpt-5.6")
    ) == pytest.approx(expected)


@pytest.mark.parametrize(
    "model, billed_input",
    [
        ("openai.gpt-5.6-sol", 9750),
        ("openai.gpt-6.1-sol", 9750),
        ("openai.gpt-5.5", 8000),
    ],
)
def test_bedrock_responses_cache_writes_without_lifetimes(
    model: str, billed_input: int
):
    provider = BedrockResponsesProvider(
        aws_profile=None,
        aws_region="us-east-1",
        base_url=None,
        kwargs={"api_key": "dummy"},
    )
    completion = usage_completion(cache_write_tokens=7000)
    completion.model = model

    expected = get_token_cost(provider.name, model, (billed_input, 100, 4000))
    assert expected is not None
    assert provider.value_cost(completion, model=Model(name=model)) == pytest.approx(
        expected
    )


def test_openai_cache_write_cost_with_untyped_lifetimes():
    # `openai` < 3.45 doesn't type `cache_write_tokens_details`, so it arrives
    # as a plain dict. model_copy bypasses the SDK's nested model conversion.
    provider = OpenAIProvider(api_key="dummy")
    completion = usage_completion(cache_write_tokens=7000)
    assert completion.usage is not None
    details = completion.usage.input_tokens_details.model_copy(
        update={
            "cache_write_tokens_details": {"ttl_30m_tokens": 7000, "ttl_12h_tokens": 0}
        }
    )
    assert isinstance(details.cache_write_tokens_details, dict)
    completion.usage.input_tokens_details = details

    expected = get_token_cost("OpenAI", "gpt-5.6", (8000 + int(0.25 * 7000), 100, 4000))
    assert provider.value_cost(
        completion, model=Model(name="gpt-5.6")
    ) == pytest.approx(expected)


def test_openai_structured_output_wrong_shape_raises_incomplete_response_error():
    """Valid JSON that isn't shaped like the requested object (e.g. a bare
    array instead of a dict) isn't a decode error, but it's the same kind of
    unusable response as a truncated one."""
    from chatlas._turn import StructuredOutputError

    response = structured_response([output_message("[]")])

    with pytest.raises(StructuredOutputError, match="expected shape"):
        OpenAIProvider._response_as_turn(response, has_data_model=True)


def test_openai_structured_output_prose_reply_is_quoted_in_error():
    from chatlas._turn import StructuredOutputError

    response = structured_response([output_message("Sorry, I can't help.")])

    with pytest.raises(StructuredOutputError, match="It replied: .Sorry"):
        OpenAIProvider._response_as_turn(response, has_data_model=True)
