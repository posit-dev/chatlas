from typing import Literal, cast
from unittest.mock import MagicMock, patch

import httpx
import httpx2
import pytest
from anthropic.types import (
    CacheCreation,
    CitationCharLocation,
    CitationsDelta,
    CitationsWebSearchResultLocation,
    DocumentBlock,
    Message,
    MessageDeltaUsage,
    RawContentBlockDeltaEvent,
    RawContentBlockStartEvent,
    RawContentBlockStopEvent,
    RawMessageDeltaEvent,
    RawMessageStartEvent,
    RedactedThinkingBlock,
    ServerToolUsage,
    ServerToolUseBlock,
    TextBlock,
    TextDelta,
    ToolUseBlock,
    Usage,
    WebFetchBlock,
    WebFetchToolResultBlock,
    WebSearchResultBlock,
    WebSearchToolResultBlock,
)
from chatlas import (
    AssistantTurn,
    ChatAnthropic,
    Turn,
    UserTurn,
    content_image_file,
    tool_web_fetch,
    tool_web_search,
)
from chatlas._chat import finalize_assistant_turn
from chatlas._content import (
    ContentDocument,
    ContentImageInline,
    ContentJson,
    ContentPDF,
    ContentUploaded,
)
from chatlas._model import Model
from chatlas._provider_anthropic import (
    _ANTHROPIC_FINISH_REASON_MAP,
    AnthropicProvider,
    add_nonstreaming_timeout,
    anthropic_document_sources,
    anthropic_fetch_result,
    serving_model,
)
from chatlas._provider_anthropic import (
    normalize_finish_reason as anthropic_normalize_finish_reason,
)
from chatlas._structured_output import fallback_instruction, supports_structured_outputs
from chatlas._tokens import get_token_cost, token_usage, tokens_reset
from chatlas._turn import StructuredOutputError
from chatlas.types import (
    ContentCitation,
    ContentText,
    ContentToolRequest,
    ContentToolRequestSearch,
    ContentToolResponseFetch,
    ContentToolResponseSearch,
    ContentToolResult,
)
from chatlas.types.anthropic import ChatClientArgs, SubmitInputArgs
from pydantic import BaseModel, Field

from .conftest import (
    assert_data_extraction,
    assert_document_local,
    assert_images_inline,
    assert_images_remote,
    assert_pdf_local,
    assert_pdf_remote,
    assert_tool_web_fetch,
    assert_tool_web_search,
    assert_tools_async,
    assert_tools_parallel,
    assert_tools_sequential,
    assert_tools_simple,
    assert_tools_simple_stream_content,
    assert_turns_existing,
    assert_turns_system,
    retry_api_call,
)


def test_normalize_finish_reason_maps_known_reasons():
    assert anthropic_normalize_finish_reason("end_turn") == "success"
    assert anthropic_normalize_finish_reason("max_tokens") == "max_tokens"
    assert anthropic_normalize_finish_reason("stop_sequence") == "stop_sequence"
    assert (
        anthropic_normalize_finish_reason("model_context_window_exceeded")
        == "context_window"
    )
    assert anthropic_normalize_finish_reason("refusal") == "content_filter"
    assert anthropic_normalize_finish_reason("tool_use") == "tool_use"


def test_normalize_finish_reason_maps_tool_use_explicitly():
    # tool_use must be an explicit mapping, not an incidental passthrough of an
    # unknown reason, so it isn't confused with a truly unrecognized reason.
    assert "tool_use" in _ANTHROPIC_FINISH_REASON_MAP


def test_normalize_finish_reason_passes_through_unknown():
    assert anthropic_normalize_finish_reason("some_new_reason") == "some_new_reason"


def test_normalize_finish_reason_handles_none():
    assert anthropic_normalize_finish_reason(None) is None


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("claude-sonnet-4-5", True),
        ("claude-opus-5", True),
        ("claude-haiku-10", True),
        ("claude-3-5-sonnet-20240620", False),
        # Bedrock model IDs
        ("anthropic.claude-sonnet-4-5-20250929-v1:0", True),
        ("us.anthropic.claude-sonnet-5-5-v1:0", True),
        ("global.anthropic.claude-opus-5-5-v1:0", True),
        ("us-gov.anthropic.claude-sonnet-4-5-20250929-v1:0", True),
        ("anthropic.claude-3-5-sonnet-20240620-v1:0", False),
    ],
)
def test_supports_structured_outputs_for_supported_model_names(model, expected):
    assert supports_structured_outputs(model) is expected


def mock_transport(timeouts: list[dict[str, float | None]]) -> httpx2.MockTransport:
    def respond(request: httpx2.Request) -> httpx2.Response:
        timeouts.append(request.extensions["timeout"])
        return httpx2.Response(
            200,
            json={
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "claude-haiku-5-5",
                "content": [{"type": "text", "text": "hi"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 1, "output_tokens": 1},
            },
        )

    return httpx2.MockTransport(respond)


@pytest.mark.parametrize(
    "client_kwargs, expected_read_timeout",
    [({}, 600), ({"timeout": 30}, 30), ({"timeout": None}, None)],
)
@pytest.mark.asyncio
async def test_nonstreaming_request_at_default_max_tokens_uses_client_timeout(
    client_kwargs: ChatClientArgs, expected_read_timeout: float | None
):
    timeouts: list[dict[str, float | None]] = []
    kwargs: ChatClientArgs = {
        "http_client": httpx2.AsyncClient(transport=mock_transport(timeouts))
    }
    kwargs.update(client_kwargs)
    provider = AnthropicProvider(api_key="fake", kwargs=kwargs)
    await provider.chat_perform_async(
        stream=False,
        turns=[UserTurn("hi")],
        tools={},
        model=Model(name="claude-haiku-5-5"),
    )
    assert timeouts[0]["read"] == expected_read_timeout


def test_streaming_request_keeps_sdk_idle_timeout():
    kwargs: SubmitInputArgs = {"stream": True}
    add_nonstreaming_timeout(kwargs, 600)
    assert "timeout" not in kwargs


def chat_func(system_prompt: str = "", **kwargs):
    return ChatAnthropic(
        system_prompt=system_prompt,
        model="claude-haiku-5-5",
        **kwargs,
    )


@pytest.mark.vcr
def test_anthropic_simple_request():
    chat = chat_func(
        system_prompt="Be as terse as possible; no punctuation",
    )
    chat.chat("What is 1 + 1?")
    turn = chat.get_last_turn()
    assert turn is not None
    assert turn.tokens == (32, 3, 0)
    assert turn.finish_reason == "success"


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_anthropic_simple_streaming_request():
    chat = chat_func(
        system_prompt="Be as terse as possible; no punctuation",
    )
    res = []
    foo = await chat.stream_async("What is 1 + 1?")
    async for x in foo:
        res.append(x)
    assert "2" in "".join(res)
    turn = chat.get_last_turn()
    assert turn is not None
    assert turn.finish_reason == "success"


@pytest.mark.vcr
def test_anthropic_respects_turns_interface():
    assert_turns_system(chat_func)
    assert_turns_existing(chat_func)


@pytest.mark.vcr
@retry_api_call
def test_anthropic_tool_variations():
    assert_tools_simple(chat_func)
    assert_tools_simple_stream_content(chat_func)
    assert_tools_sequential(chat_func, total_calls=6)


@pytest.mark.vcr
@retry_api_call
def test_anthropic_tool_variations_parallel():
    assert_tools_parallel(chat_func)


@pytest.mark.vcr
@pytest.mark.asyncio
@retry_api_call
async def test_anthropic_tool_variations_async():
    await assert_tools_async(chat_func)


@pytest.mark.vcr
def test_anthropic_web_fetch():
    def chat_fun(**kwargs):
        return ChatAnthropic(
            model="claude-haiku-5-5",
            kwargs={"default_headers": {"anthropic-beta": "web-fetch-2025-09-10"}},
            **kwargs,
        )

    chat = assert_tool_web_fetch(chat_fun, tool_web_fetch())
    fetched = [
        c
        for turn in chat.get_turns()
        for c in turn.contents
        if isinstance(c, ContentToolResponseFetch)
    ]
    assert fetched and fetched[0].url
    assert fetched[0].status == "success"


@pytest.mark.vcr
def test_anthropic_web_search():
    chat = assert_tool_web_search(chat_func, tool_web_search())
    results = [
        c
        for turn in chat.get_turns()
        for c in turn.contents
        if isinstance(c, ContentToolResponseSearch)
    ]
    assert results and results[0].sources
    assert all(s.url for s in results[0].sources)
    assert any(s.title for s in results[0].sources)


@pytest.mark.vcr
def test_anthropic_web_search_streaming():
    chat = chat_func()
    chat.register_tool(tool_web_search())
    items = list(
        chat.stream(
            "When was ggplot2 1.0.0 released to CRAN? Answer in YYYY-MM-DD format.",
            content="all",
        )
    )
    answer = "".join(x for x in items if isinstance(x, str))
    cites = [x for x in items if isinstance(x, ContentCitation)]
    results = [x for x in items if isinstance(x, ContentToolResponseSearch)]
    reqs = [x for x in items if isinstance(x, ContentToolRequestSearch)]
    assert results and results[0].sources
    assert reqs and reqs[0].query
    assert cites and all(c.source and c.source.url for c in cites)
    assert any(c.cited_quote for c in cites)  # Anthropic supplies source-side quotes
    for c in cites:
        assert c.grounded_span is not None
        assert c.grounded_span in answer  # answer-side span
        assert c.extra is not None  # raw payload retained
    # interleaved: at least one citation is not the very last item
    cite_idx = [i for i, x in enumerate(items) if isinstance(x, ContentCitation)]
    assert cite_idx and min(cite_idx) < len(items) - 1


@pytest.mark.vcr
def test_anthropic_web_search_citations():
    """Test that citations from web search are ContentCitation items in the turn."""
    chat = chat_func()
    chat.register_tool(tool_web_search())
    chat.chat("When was ggplot2 1.0.0 released to CRAN? Answer in YYYY-MM-DD format.")

    turn = chat.get_last_turn()
    assert turn is not None

    answer = "".join(c.text for c in turn.contents if isinstance(c, ContentText))
    cites = [c for c in turn.contents if isinstance(c, ContentCitation)]
    assert cites, "expected ContentCitation items in turn contents"
    assert all(c.source and c.source.url for c in cites)
    for c in cites:
        assert c.grounded_span is not None
        assert c.grounded_span in answer  # answer-side span
        assert c.extra is not None  # raw payload retained


def test_anthropic_web_fetch_citation_uses_document_index_for_source():
    provider = AnthropicProvider(
        api_key="dummy", kwargs=None
    )
    completion = Message(
        id="msg",
        type="message",
        role="assistant",
        model="claude-sonnet-4-5",
        content=[
            web_fetch_result("https://first.example", "First document"),
            web_fetch_result("https://second.example", "Second document"),
            TextBlock(
                type="text",
                text="Grounded answer",
                citations=[
                    CitationCharLocation(
                        type="char_location",
                        cited_text="second source evidence",
                        document_index=1,
                        document_title="Second document",
                        start_char_index=0,
                        end_char_index=22,
                    )
                ],
            ),
        ],
        stop_reason="end_turn",
        stop_sequence=None,
        usage=Usage(input_tokens=1, output_tokens=1),
    )

    turn = provider._as_turn(completion)
    citation = next(c for c in turn.contents if isinstance(c, ContentCitation))

    assert citation.source is not None
    assert citation.source.url == "https://second.example"
    assert citation.source.title == "Second document"


def test_anthropic_stream_usage_takes_cumulative_message_delta_counts():
    # With server tools, message_delta carries the cumulative input and cache
    # counts, which differ from message_start (values from the
    # test_anthropic_web_search_streaming recording).
    provider = AnthropicProvider(api_key="dummy", cache="1h")
    start_usage = Usage(
        input_tokens=2247,
        cache_creation=CacheCreation(
            ephemeral_5m_input_tokens=0, ephemeral_1h_input_tokens=0
        ),
        cache_creation_input_tokens=0,
        cache_read_input_tokens=0,
        output_tokens=26,
    )
    start = RawMessageStartEvent(
        type="message_start",
        message=Message(
            id="msg",
            type="message",
            role="assistant",
            model="claude-haiku-4-5",
            content=[],
            stop_reason=None,
            stop_sequence=None,
            usage=start_usage,
        ),
    )
    delta = RawMessageDeltaEvent.model_validate(
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn", "stop_sequence": None},
            "usage": MessageDeltaUsage(
                input_tokens=2254,
                cache_creation_input_tokens=17269,
                cache_read_input_tokens=0,
                output_tokens=110,
                server_tool_use=ServerToolUsage(
                    web_search_requests=1, web_fetch_requests=0
                ),
            ).model_dump(),
        }
    )

    completion = provider.stream_merge_chunks(None, start)
    completion = provider.stream_merge_chunks(completion, delta)

    assert completion.usage.input_tokens == 2254
    assert completion.usage.cache_creation_input_tokens == 17269
    assert completion.usage.cache_read_input_tokens == 0
    assert completion.usage.output_tokens == 110
    assert completion.usage.server_tool_use == ServerToolUsage(
        web_search_requests=1, web_fetch_requests=0
    )
    assert provider.value_tokens(completion) == (2254 + 17269, 110, 0)
    # Server tools add five-minute writes even with a one-hour prompt cache.
    model = Model(name=completion.model)
    expected = get_token_cost(provider.name, model.name, (2254 + 17269 * 1.25, 110, 0))
    assert expected is not None
    assert provider.value_cost(completion, model=model) == pytest.approx(expected)


def test_anthropic_stream_usage_keeps_message_start_counts_omitted_by_delta():
    provider = AnthropicProvider(api_key="dummy", kwargs=None)
    start = RawMessageStartEvent(
        type="message_start",
        message=Message(
            id="msg",
            type="message",
            role="assistant",
            model="claude-haiku-4-5",
            content=[],
            stop_reason=None,
            stop_sequence=None,
            usage=Usage(
                input_tokens=3,
                cache_creation_input_tokens=37,
                cache_read_input_tokens=17269,
                output_tokens=1,
            ),
        ),
    )
    delta = RawMessageDeltaEvent.model_validate(
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn", "stop_sequence": None},
            "usage": {"output_tokens": 10},
        }
    )

    completion = provider.stream_merge_chunks(None, start)
    completion = provider.stream_merge_chunks(completion, delta)

    assert provider.value_tokens(completion) == (3 + 37, 10, 17269)


def cache_write_completion(model: str = "claude-haiku-4-5") -> Message:
    return Message(
        id="msg",
        type="message",
        role="assistant",
        model=model,
        content=[TextBlock(type="text", text="hi")],
        stop_reason="end_turn",
        stop_sequence=None,
        usage=Usage(
            input_tokens=10,
            cache_creation_input_tokens=1000,
            cache_read_input_tokens=200,
            output_tokens=5,
        ),
    )


@pytest.mark.parametrize("cache, multiplier", [("5m", 1.25), ("1h", 2.0)])
def test_anthropic_cache_writes_count_as_raw_tokens_but_cost_extra(
    cache: Literal["5m", "1h"], multiplier: float
):
    model = Model(name="claude-haiku-4-5")
    provider = AnthropicProvider(api_key="dummy", cache=cache, kwargs=None)
    completion = cache_write_completion()

    # Token counts are what the API reported; the cache-write premium is a
    # pricing concern only.
    assert provider.value_tokens(completion) == (10 + 1000, 5, 200)
    expected = get_token_cost(
        "Anthropic", "claude-haiku-4-5", (10 + int(1000 * multiplier), 5, 200)
    )
    assert provider.value_cost(completion, model=model) == pytest.approx(expected)


def test_anthropic_prices_mixed_cache_lifetimes():
    provider = AnthropicProvider(api_key="dummy", cache="1h")
    completion = cache_write_completion()
    completion.usage.cache_creation = CacheCreation(
        ephemeral_5m_input_tokens=600, ephemeral_1h_input_tokens=400
    )
    model = Model(name=completion.model)

    expected = get_token_cost(provider.name, model.name, (10 + 750 + 800, 5, 200))
    assert expected is not None
    assert provider.value_cost(completion, model=model) == pytest.approx(expected)


@pytest.mark.parametrize(
    "provider_name, requested_model, response_model",
    [
        ("Anthropic", "claude-haiku-4-5", "claude-haiku-4-5"),
        ("AWS/Bedrock", "us.anthropic.claude-sonnet-5", "claude-sonnet-5"),
    ],
)
def test_anthropic_session_usage_cost_includes_cache_write_premium(
    provider_name: str, requested_model: str, response_model: str
):
    tokens_reset()
    model = Model(name=requested_model)
    provider = AnthropicProvider(name=provider_name, api_key="dummy")
    completion = cache_write_completion(response_model)
    turn = finalize_assistant_turn(
        provider, model, AssistantTurn("hi", completion=completion)
    )

    expected = get_token_cost(provider.name, model.name, (10 + 1250, 5, 200))
    assert expected is not None
    assert turn.cost == pytest.approx(expected)
    usage = token_usage()
    assert usage is not None
    assert usage[0]["input"] == 10 + 1000
    assert usage[0]["cost"] == pytest.approx(expected)
    tokens_reset()


def test_anthropic_cache_write_premium_does_not_count_toward_long_prompt():
    provider = AnthropicProvider(api_key="dummy", kwargs=None)
    completion = Message(
        id="msg",
        type="message",
        role="assistant",
        model="claude-haiku-5-5",
        content=[TextBlock(type="text", text="hi")],
        usage=Usage(
            input_tokens=0, cache_creation_input_tokens=90_000, output_tokens=5
        ),
    )

    # Billed as 112.5k input tokens, but the prompt is under the 100k limit.
    cost = provider.value_cost(completion, model=Model(name="claude-haiku-5-5"))
    assert cost == pytest.approx((90_000 * 1.25 * 0.1 + 5 * 0.5) / 1e6)


def test_anthropic_web_fetch_citation_stream_uses_document_index_for_source():
    provider = AnthropicProvider(
        api_key="dummy", kwargs=None
    )
    completion = Message(
        id="msg",
        type="message",
        role="assistant",
        model="claude-sonnet-4-5",
        content=[
            web_fetch_result("https://first.example", "First document"),
            web_fetch_result("https://second.example", "Second document"),
            TextBlock(
                type="text",
                text="Grounded answer",
                citations=[
                    CitationCharLocation(
                        type="char_location",
                        cited_text="second source evidence",
                        document_index=1,
                        document_title="Second document",
                        start_char_index=0,
                        end_char_index=22,
                    )
                ],
            ),
        ],
        stop_reason="end_turn",
        stop_sequence=None,
        usage=Usage(input_tokens=1, output_tokens=1),
    )

    contents = provider.stream_content(
        RawContentBlockStopEvent(type="content_block_stop", index=2),
        completion,
    )
    citation = next(c for c in contents if isinstance(c, ContentCitation))

    assert citation.source is not None
    assert citation.source.url == "https://second.example"
    assert citation.source.title == "Second document"


def test_anthropic_citation_with_url_keeps_its_own_source():
    provider = AnthropicProvider(
        api_key="dummy", kwargs=None
    )
    completion = Message(
        id="msg",
        type="message",
        role="assistant",
        model="claude-sonnet-4-5",
        content=[
            TextBlock(
                type="text",
                text="Grounded answer",
                citations=[
                    CitationsWebSearchResultLocation(
                        type="web_search_result_location",
                        cited_text="search evidence",
                        encrypted_index="x",
                        title="Search result",
                        url="https://search.example",
                    )
                ],
            )
        ],
        stop_reason="end_turn",
        stop_sequence=None,
        usage=Usage(input_tokens=1, output_tokens=1),
    )

    turn = provider._as_turn(completion)
    citation = next(c for c in turn.contents if isinstance(c, ContentCitation))

    assert citation.source is not None
    assert citation.source.url == "https://search.example"
    assert citation.source.title == "Search result"


def test_anthropic_web_fetch_citation_with_invalid_document_index_has_no_source():
    provider = AnthropicProvider(
        api_key="dummy", kwargs=None
    )
    completion = Message(
        id="msg",
        type="message",
        role="assistant",
        model="claude-sonnet-4-5",
        content=[
            web_fetch_result("https://first.example", "First document"),
            TextBlock(
                type="text",
                text="Grounded answer",
                citations=[
                    CitationCharLocation(
                        type="char_location",
                        cited_text="missing source evidence",
                        document_index=1,
                        document_title="Missing document",
                        start_char_index=0,
                        end_char_index=23,
                    )
                ],
            ),
        ],
        stop_reason="end_turn",
        stop_sequence=None,
        usage=Usage(input_tokens=1, output_tokens=1),
    )

    turn = provider._as_turn(completion)
    citation = next(c for c in turn.contents if isinstance(c, ContentCitation))

    assert citation.source is None


def test_anthropic_web_fetch_citation_resolves_across_turns():
    provider = AnthropicProvider(
        api_key="dummy", kwargs=None
    )

    turn_1_fetch = web_fetch_result("https://a.example", "First document")
    prior_turns = [
        UserTurn("Look at https://a.example"),
        AssistantTurn(
            [
                anthropic_fetch_result(turn_1_fetch),
            ],
            finish_reason="stop",
        ),
    ]

    completion = Message(
        id="msg",
        type="message",
        role="assistant",
        model="claude-sonnet-4-5",
        content=[
            web_fetch_result("https://b.example", "Second document"),
            TextBlock(
                type="text",
                text="Comparing both pages",
                citations=[
                    CitationCharLocation(
                        type="char_location",
                        cited_text="claim about the first page",
                        document_index=0,
                        document_title="First document",
                        start_char_index=0,
                        end_char_index=27,
                    ),
                    CitationCharLocation(
                        type="char_location",
                        cited_text="claim about the second page",
                        document_index=1,
                        document_title="Second document",
                        start_char_index=28,
                        end_char_index=56,
                    ),
                ],
            ),
        ],
        stop_reason="end_turn",
        stop_sequence=None,
        usage=Usage(input_tokens=1, output_tokens=1),
    )

    turn = provider._as_turn(completion, turns=prior_turns)
    citations = [c for c in turn.contents if isinstance(c, ContentCitation)]

    assert citations[0].source is not None
    assert citations[0].source.url == "https://a.example"
    assert citations[1].source is not None
    assert citations[1].source.url == "https://b.example"


def test_anthropic_web_fetch_citation_accounts_for_attached_document():
    provider = AnthropicProvider(
        api_key="dummy", kwargs=None
    )

    prior_turns = [
        UserTurn(
            [
                ContentPDF(data=b"%PDF-1.4 fake", filename="report.pdf"),
                "Compare this report with https://site.example",
            ]
        ),
    ]

    completion = Message(
        id="msg",
        type="message",
        role="assistant",
        model="claude-sonnet-4-5",
        content=[
            web_fetch_result("https://site.example", "Site page"),
            TextBlock(
                type="text",
                text="The report and the site disagree",
                citations=[
                    CitationCharLocation(
                        type="char_location",
                        cited_text="claim from the PDF",
                        document_index=0,
                        document_title="report.pdf",
                        start_char_index=0,
                        end_char_index=19,
                    ),
                    CitationCharLocation(
                        type="char_location",
                        cited_text="claim from the site",
                        document_index=1,
                        document_title="Site page",
                        start_char_index=20,
                        end_char_index=40,
                    ),
                ],
            ),
        ],
        stop_reason="end_turn",
        stop_sequence=None,
        usage=Usage(input_tokens=1, output_tokens=1),
    )

    turn = provider._as_turn(completion, turns=prior_turns)
    citations = [c for c in turn.contents if isinstance(c, ContentCitation)]

    # The PDF has no URL to attribute -- must stay unresolved, not
    # borrow the fetched page's URL.
    assert citations[0].source is None
    # The fetch keeps its own, correctly-offset URL.
    assert citations[1].source is not None
    assert citations[1].source.url == "https://site.example"


def test_anthropic_web_fetch_citation_uses_pdf_url_when_present():
    provider = AnthropicProvider(
        api_key="dummy", kwargs=None
    )

    prior_turns = [
        UserTurn(
            [
                ContentPDF(
                    url="https://docs.example/report.pdf", filename="report.pdf"
                ),
                "Summarize this report.",
            ]
        ),
    ]

    completion = Message(
        id="msg",
        type="message",
        role="assistant",
        model="claude-sonnet-4-5",
        content=[
            TextBlock(
                type="text",
                text="The report says X",
                citations=[
                    CitationCharLocation(
                        type="char_location",
                        cited_text="claim from the PDF",
                        document_index=0,
                        document_title="report.pdf",
                        start_char_index=0,
                        end_char_index=18,
                    ),
                ],
            ),
        ],
        stop_reason="end_turn",
        stop_sequence=None,
        usage=Usage(input_tokens=1, output_tokens=1),
    )

    turn = provider._as_turn(completion, turns=prior_turns)
    citation = next(c for c in turn.contents if isinstance(c, ContentCitation))

    assert citation.source is not None
    assert citation.source.url == "https://docs.example/report.pdf"


def test_anthropic_web_fetch_citation_accounts_for_tool_result_documents():
    provider = AnthropicProvider(
        api_key="dummy", kwargs=None
    )

    request = ContentToolRequest(id="call-1", name="lookup", arguments={})
    prior_turns = [
        UserTurn("Compare the handbook with https://site.example"),
        AssistantTurn([request], finish_reason="tool_use"),
        UserTurn(
            [
                ContentToolResult(
                    value=[
                        {
                            "type": "document",
                            "source": {
                                "type": "url",
                                "url": "https://docs.example/handbook.pdf",
                            },
                        },
                        # Search results are cited by `search_result_index`, so
                        # they don't take a `document_index` slot.
                        {
                            "type": "search_result",
                            "source": "https://kb.example/entry",
                            "title": "KB entry",
                            "content": [{"type": "text", "text": "Entry"}],
                        },
                        {
                            "type": "document",
                            "source": {
                                "type": "text",
                                "media_type": "text/plain",
                                "data": "Internal notes",
                            },
                        },
                    ],
                    model_format="as_is",
                    request=request,
                ),
            ]
        ),
    ]

    completion = Message(
        id="msg",
        type="message",
        role="assistant",
        model="claude-sonnet-4-5",
        content=[
            web_fetch_result("https://site.example", "Site page"),
            TextBlock(
                type="text",
                text="The handbook, the notes and the site disagree",
                citations=[
                    CitationCharLocation(
                        type="char_location",
                        cited_text="claim from the handbook",
                        document_index=0,
                        document_title=None,
                        start_char_index=0,
                        end_char_index=23,
                    ),
                    CitationCharLocation(
                        type="char_location",
                        cited_text="claim from the notes",
                        document_index=1,
                        document_title=None,
                        start_char_index=24,
                        end_char_index=44,
                    ),
                    CitationCharLocation(
                        type="char_location",
                        cited_text="claim from the site",
                        document_index=2,
                        document_title="Site page",
                        start_char_index=45,
                        end_char_index=64,
                    ),
                ],
            ),
        ],
        stop_reason="end_turn",
        stop_sequence=None,
        usage=Usage(input_tokens=1, output_tokens=1),
    )

    turn = provider._as_turn(completion, turns=prior_turns)
    citations = [c for c in turn.contents if isinstance(c, ContentCitation)]

    assert citations[0].source is not None
    assert citations[0].source.url == "https://docs.example/handbook.pdf"
    # A text document has no URL to attribute.
    assert citations[1].source is None
    assert citations[2].source is not None
    assert citations[2].source.url == "https://site.example"


def test_anthropic_document_sources_does_not_serialize_tool_results():
    # Resolving citations walks every prior tool result, but only one sent
    # as-is can hold document blocks. Serializing other results (e.g. a
    # DataFrame's `.to_json()`) would be wasted work on every citation.
    class CountingValue:
        to_json_calls = 0

        def to_json(self) -> str:
            self.to_json_calls += 1
            return "[]"

    request = ContentToolRequest(id="call-1", name="lookup", arguments={})
    turns = [
        UserTurn("hi"),
        AssistantTurn([request], finish_reason="tool_use"),
        UserTurn([ContentToolResult(value=CountingValue(), request=request)]),
    ]

    assert anthropic_document_sources(turns, []) == []
    assert turns[2].contents[0].value.to_json_calls == 0


def web_fetch_result(url: str, title: str) -> WebFetchToolResultBlock:
    return WebFetchToolResultBlock(
        type="web_fetch_tool_result",
        tool_use_id=f"fetch-{url}",
        content=WebFetchBlock(
            type="web_fetch_result",
            url=url,
            content=DocumentBlock(
                type="document",
                title=title,
                source={
                    "type": "text",
                    "media_type": "text/plain",
                    "data": "",
                },
            ),
        ),
    )


def test_anthropic_concurrent_streams_dont_share_state():
    """Two streams on one provider must not cross-contaminate citations.

    `Chat.__deepcopy__` shares a single provider across forked chats (e.g. every
    `eval_inspect` sample), and those forks stream concurrently, so anything
    `stream_content` needs across chunks has to live with the stream -- not on
    the provider.
    """
    provider = AnthropicProvider(
        api_key="dummy", kwargs=None
    )

    def events(text: str, url: str):
        return [
            RawMessageStartEvent(
                type="message_start",
                message=Message(
                    id="msg",
                    type="message",
                    role="assistant",
                    model="claude-sonnet-4-5",
                    content=[],
                    stop_reason=None,
                    stop_sequence=None,
                    usage=Usage(input_tokens=1, output_tokens=1),
                ),
            ),
            RawContentBlockStartEvent(
                type="content_block_start",
                index=0,
                # Anthropic sends `citations: []` on citation-bearing blocks
                content_block=TextBlock(type="text", text="", citations=[]),
            ),
            RawContentBlockDeltaEvent(
                type="content_block_delta",
                index=0,
                delta=TextDelta(type="text_delta", text=text),
            ),
            RawContentBlockDeltaEvent(
                type="content_block_delta",
                index=0,
                delta=CitationsDelta(
                    type="citations_delta",
                    citation=CitationsWebSearchResultLocation(
                        type="web_search_result_location",
                        cited_text=f"quote from {url}",
                        encrypted_index="x",
                        title="t",
                        url=url,
                    ),
                ),
            ),
            RawContentBlockStopEvent(type="content_block_stop", index=0),
        ]

    stream_a = events("alpha answer", "https://a.com")
    stream_b = events("beta answer", "https://b.com")

    # Interleave the two streams chunk-for-chunk, as concurrent samples would.
    completions: dict[str, object] = {"a": None, "b": None}
    cites: dict[str, list[ContentCitation]] = {"a": [], "b": []}
    for chunk_a, chunk_b in zip(stream_a, stream_b):
        for key, chunk in (("a", chunk_a), ("b", chunk_b)):
            completions[key] = provider.stream_merge_chunks(completions[key], chunk)
            cites[key].extend(
                c
                for c in provider.stream_content(chunk, completions[key])
                if isinstance(c, ContentCitation)
            )

    assert len(cites["a"]) == 1
    assert len(cites["b"]) == 1
    cite_a, cite_b = cites["a"][0], cites["b"][0]
    assert cite_a.source and cite_a.source.url == "https://a.com"
    assert cite_a.grounded_span == "alpha answer"
    assert cite_b.source and cite_b.source.url == "https://b.com"
    assert cite_b.grounded_span == "beta answer"


@pytest.mark.vcr
def test_data_extraction():
    assert_data_extraction(chat_func)


@pytest.mark.vcr
def test_stream_with_data_model():
    from chatlas._content import ContentJson

    chat = chat_func()

    class Person(BaseModel):
        name: str
        age: int

    chunks = list(chat.stream("John, age 15, won first prize", data_model=Person))
    result = "".join(chunks)
    person = Person.model_validate_json(result)
    assert person == Person(name="John", age=15)

    turn = chat.get_last_turn()
    assert turn is not None
    assert len(turn.contents) == 1
    assert isinstance(turn.contents[0], ContentJson)
    assert turn.contents[0].value == {"name": "John", "age": 15}


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_stream_async_with_data_model():
    from chatlas._content import ContentJson

    chat = chat_func()

    class Person(BaseModel):
        name: str
        age: int

    chunks = [
        chunk
        async for chunk in await chat.stream_async(
            "John, age 15, won first prize", data_model=Person
        )
    ]
    result = "".join(chunks)
    person = Person.model_validate_json(result)
    assert person == Person(name="John", age=15)

    turn = chat.get_last_turn()
    assert turn is not None
    assert len(turn.contents) == 1
    assert isinstance(turn.contents[0], ContentJson)
    assert turn.contents[0].value == {"name": "John", "age": 15}


class Person(BaseModel):
    name: str
    age: int


def tool_mode_chat():
    return ChatAnthropic(model="claude-haiku-4-5", structured_output_mode="tool")


def assert_single_json_turn(chat: ChatAnthropic):
    turn = chat.get_last_turn()
    assert turn is not None
    assert len(turn.contents) == 1
    assert isinstance(turn.contents[0], ContentJson)
    assert turn.contents[0].value == {"name": "John", "age": 15}


@pytest.mark.vcr
def test_stream_with_data_model_tool_mode():
    chat = tool_mode_chat()
    with patch.object(
        chat.provider, "chat_perform", wraps=chat.provider.chat_perform
    ) as perform:
        with pytest.warns(UserWarning, match="can.t stream"):
            chunks = list(chat.stream("John, age 15", data_model=Person))
    assert perform.call_args.kwargs["stream"] is True

    assert Person.model_validate_json("".join(chunks)) == Person(name="John", age=15)
    assert_single_json_turn(chat)


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_stream_async_with_data_model_tool_mode():
    chat = tool_mode_chat()
    with pytest.warns(UserWarning, match="can.t stream"):
        chunks = [
            chunk
            async for chunk in await chat.stream_async(
                "John, age 15", data_model=Person
            )
        ]

    assert Person.model_validate_json("".join(chunks)) == Person(name="John", age=15)
    assert_single_json_turn(chat)


@pytest.mark.vcr
def test_chat_structured_stream_true_tool_mode():
    chat = tool_mode_chat()
    with pytest.warns(UserWarning, match="can.t stream"):
        person = chat.chat_structured("John, age 15", data_model=Person, stream=True)
    assert person == Person(name="John", age=15)


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_chat_structured_async_stream_true_tool_mode():
    chat = tool_mode_chat()
    with pytest.warns(UserWarning, match="can.t stream"):
        person = await chat.chat_structured_async(
            "John, age 15", data_model=Person, stream=True
        )
    assert person == Person(name="John", age=15)


@pytest.mark.vcr
@retry_api_call
def test_anthropic_images():
    assert_images_inline(chat_func)
    assert_images_remote(chat_func)


@pytest.mark.vcr
def test_anthropic_pdfs():
    assert_pdf_local(chat_func)


@pytest.mark.vcr
def test_anthropic_pdf_url():
    assert_pdf_remote(chat_func)


@pytest.mark.vcr
def test_anthropic_document():
    assert_document_local(chat_func)


def test_anthropic_uploaded_document_block():
    c = ContentUploaded(id="file_1", mime_type="application/pdf", provider="anthropic")
    block = AnthropicProvider._as_content_block(c)
    assert block["type"] == "document"
    assert block["source"] == {"type": "file", "file_id": "file_1"}


def test_anthropic_uploaded_image_block():
    c = ContentUploaded(id="img_1", mime_type="image/png", provider="anthropic")
    block = AnthropicProvider._as_content_block(c)
    assert block["type"] == "image"
    assert block["source"] == {"type": "file", "file_id": "img_1"}


def test_anthropic_uploaded_cross_provider_raises():
    c = ContentUploaded(id="file_1", mime_type="application/pdf", provider="openai")
    with pytest.raises(ValueError, match="uploaded to provider 'openai'"):
        AnthropicProvider._as_content_block(c)


def test_anthropic_uploaded_triggers_beta_header():
    provider = AnthropicProvider()
    turn = UserTurn(
        [
            ContentUploaded(
                id="file_1", mime_type="application/pdf", provider="anthropic"
            )
        ]
    )
    args = provider._chat_perform_args(
        stream=False,
        turns=[turn],
        tools={},
        data_model=None,
        model=Model(name="claude-sonnet-4-6"),
    )
    assert args["extra_headers"]["anthropic-beta"] == "files-api-2025-04-14"


def test_anthropic_no_uploaded_omits_beta_header():
    provider = AnthropicProvider()
    turn = UserTurn(["hello"])
    args = provider._chat_perform_args(
        stream=False,
        turns=[turn],
        tools={},
        data_model=None,
        model=Model(name="claude-sonnet-4-6"),
    )
    assert "anthropic-beta" not in (args.get("extra_headers") or {})


def test_anthropic_token_count_args_keeps_beta_header():
    provider = AnthropicProvider()
    turn = UserTurn(
        [
            ContentUploaded(
                id="file_1", mime_type="application/pdf", provider="anthropic"
            )
        ]
    )
    args = provider._token_count_args(
        [turn],
        tools={},
        data_model=None,
        model=Model(name="claude-sonnet-4-6"),
    )
    assert args["extra_headers"]["anthropic-beta"] == "files-api-2025-04-14"


def test_anthropic_pdf_with_url_uses_url_source_without_downloading():
    c = ContentPDF(filename="a.pdf", url="https://example.com/a.pdf")
    block = AnthropicProvider._as_content_block(c)
    assert block["type"] == "document"
    assert block["source"] == {"type": "url", "url": "https://example.com/a.pdf"}


def test_anthropic_pdf_with_data_uses_base64_source():
    c = ContentPDF(data=b"%PDF-1.4", filename="a.pdf")
    block = AnthropicProvider._as_content_block(c)
    assert block["source"]["type"] == "base64"
    assert block["source"]["media_type"] == "application/pdf"


def test_anthropic_document_coerces_text_mime_type_to_plain_text():
    c = ContentDocument(data=b"a,b\n1,2\n", filename="data.csv", mime_type="text/csv")
    block = AnthropicProvider._as_content_block(c)
    assert block["type"] == "document"
    assert block["source"] == {
        "type": "text",
        "media_type": "text/plain",
        "data": "a,b\n1,2\n",
    }
    # The only surviving hint of what the document actually is.
    assert block["title"] == "data.csv"


def test_anthropic_document_rejects_binary_office_types():
    c = ContentDocument(
        data=b"PK\x03\x04",
        filename="report.docx",
        mime_type=(
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        ),
    )
    with pytest.raises(ValueError, match="doesn't support"):
        AnthropicProvider._as_content_block(c)


def test_anthropic_document_rejects_undecodable_bytes_with_clear_error():
    c = ContentDocument(
        data=b"\xff\xfe\x00", filename="weird.txt", mime_type="text/plain"
    )
    with pytest.raises(ValueError, match="UTF-8"):
        AnthropicProvider._as_content_block(c)


def test_anthropic_rejects_heic_images():
    c = ContentImageInline(image_content_type="image/heic", data="abcd")
    with pytest.raises(ValueError, match="image/heic"):
        AnthropicProvider._as_content_block(c)


@pytest.mark.parametrize(
    "content_type", ["image/png", "image/jpeg", "image/webp", "image/gif"]
)
def test_anthropic_image_preserves_media_type(content_type):
    c = ContentImageInline(image_content_type=content_type, data="abcd")
    block = AnthropicProvider._as_content_block(c)
    assert block["source"] == {
        "type": "base64",
        "media_type": content_type,
        "data": "abcd",
    }


@pytest.mark.vcr
def test_anthropic_empty_response():
    chat = chat_func()
    chat.chat("Respond with only two blank lines")
    resp = chat.chat("What's 1+1? Just give me the number")
    assert "2" == str(resp).strip()


@pytest.mark.vcr
def test_anthropic_image_tool(test_images_dir):
    def get_picture():
        "Returns an image"
        # Local copy of https://upload.wikimedia.org/wikipedia/commons/4/47/PNG_transparency_demonstration_1.png
        # Using resize='none' to avoid platform-specific encoding differences
        return content_image_file(test_images_dir / "dice.png", resize="none")

    chat = chat_func()
    chat.register_tool(get_picture)

    res = chat.chat(
        "You have a tool called 'get_picture' available to you. "
        "When called, it returns an image. "
        "Tell me what you see in the image."
    )

    assert "dice" in res.get_content()


def test_anthropic_custom_http_client():
    ChatAnthropic(kwargs={"http_client": httpx2.AsyncClient()})


def test_anthropic_legacy_httpx_client_rejected():
    # anthropic>=1.0 only accepts httpx2 clients
    with pytest.raises(TypeError, match="httpx2"):
        ChatAnthropic(kwargs={"http_client": httpx.AsyncClient()})


@pytest.mark.vcr
def test_anthropic_list_models():
    models = chat_func().list_models()
    assert models is not None
    assert len(models) > 0
    assert "id" in models[0]
    assert all(isinstance(m.get("max_context_length"), int) for m in models)


def test_anthropic_empty_assistant_turn_placeholder():
    """Empty assistant turns get a placeholder instead of being dropped (#416).

    Dropping the turn could produce two consecutive user messages, violating
    the API's user/assistant alternation requirement.
    """
    chat = chat_func()
    chat.set_turns(
        [
            UserTurn("Don't say anything"),
            AssistantTurn([]),
            UserTurn("What did I just say?"),
        ]
    )

    # Get the message params that would be sent to the API
    provider = cast(AnthropicProvider, chat.provider)
    turns_json = provider._as_message_params(chat.get_turns())

    # The empty assistant turn is kept (with placeholder content), so
    # user/assistant roles still alternate as the API requires
    assert [m["role"] for m in turns_json] == ["user", "assistant", "user"]
    assert turns_json[1]["content"] == [{"type": "text", "text": "[empty string]"}]
    assert turns_json[2]["content"][0]["text"] == "What did I just say?"  # type: ignore


@pytest.mark.vcr
def test_anthropic_nested_data_model_extraction():
    """
    Test that nested Pydantic models work for structured data extraction.

    This is a regression test for issue #100 where data extraction failed with
    nested models because $defs was placed inside the 'data' property instead
    of at the root of input_schema, breaking $ref JSON pointer references.

    See: https://github.com/posit-dev/chatlas/issues/100
    """

    # Models from issue #100
    class Classification(BaseModel):
        name: Literal[
            "Politics", "Sports", "Technology", "Entertainment", "Business", "Other"
        ] = Field(description="The category name")
        score: float = Field(
            description="The classification score for the category, ranging from 0.0 to 1.0."
        )

    class Classifications(BaseModel):
        """Array of classification results. The scores should sum to 1."""

        classifications: list[Classification]

    text = (
        "The new quantum computing breakthrough could revolutionize the tech industry."
    )

    chat = chat_func(system_prompt="You are a friendly but terse assistant.")
    data = chat.chat_structured(text, data_model=Classifications)

    # Verify we got a valid response with the nested structure
    assert isinstance(data, Classifications)
    assert len(data.classifications) > 0

    # Check that at least one classification is Technology (the obvious choice)
    categories = [c.name for c in data.classifications]
    assert "Technology" in categories, f"Expected 'Technology' in {categories}"

    # Verify scores are valid floats between 0 and 1
    for classification in data.classifications:
        assert 0.0 <= classification.score <= 1.0, (
            f"Score {classification.score} should be between 0 and 1"
        )


def test_anthropic_reasoning_int_budget():
    """An int `reasoning` maps to a fixed thinking budget (regression)."""
    chat = ChatAnthropic(reasoning=2048)
    assert chat.kwargs_chat == {"thinking": {"type": "enabled", "budget_tokens": 2048}}


def test_anthropic_reasoning_effort_string():
    """A string `reasoning` enables adaptive thinking via output_config (#997)."""
    chat = ChatAnthropic(reasoning="high")
    assert chat.kwargs_chat == {
        "thinking": {"type": "adaptive"},
        "output_config": {"effort": "high"},
    }


def test_anthropic_adaptive_effort_merges_with_structured_output():
    """When extracting data, adaptive effort merges into the native output_config."""

    class Person(BaseModel):
        name: str

    provider = AnthropicProvider()
    args = provider._chat_perform_args(
        stream=False,
        turns=[],
        tools={},
        data_model=Person,
        kwargs={
            "thinking": {"type": "adaptive"},
            "output_config": {"effort": "high"},
        },
        model=Model(name="claude-sonnet-4-6", structured_output_mode="native"),
    )
    output_config = args["output_config"]
    assert output_config["effort"] == "high"
    assert output_config["format"]["type"] == "json_schema"


@pytest.mark.vcr
def test_anthropic_token_count_complete_exceeds_new():
    chat = ChatAnthropic(
        model="claude-sonnet-4-6", system_prompt="You are a terse assistant."
    )
    chat.set_turns(
        [
            UserTurn("an earlier question with some length to it"),
            AssistantTurn("an earlier answer", tokens=(10, 5, 0)),
        ]
    )
    new_only = chat.token_count("and one more question", include="new")
    complete = chat.token_count("and one more question", include="complete")

    assert new_only > 0
    assert complete > new_only


def truncated_structured_message() -> "Message":
    """A structured-output response cut short by the `max_tokens` limit (gh-315)."""
    return Message.construct(
        id="msg_1",
        type="message",
        role="assistant",
        model="claude-haiku-5-5",
        stop_reason="max_tokens",
        stop_sequence=None,
        content=[TextBlock(type="text", text='{"comments": [{"body": "trunc')],
        usage=None,
    )


def test_anthropic_truncated_structured_output_errors_helpfully():
    provider = cast(AnthropicProvider, chat_func().provider)

    with pytest.raises(ValueError, match="max_tokens"):
        provider._as_turn(truncated_structured_message(), has_data_model=True)


def test_anthropic_truncated_plain_text_still_returns_a_turn():
    # Without a data model there's nothing to parse, so the partial text is
    # still worth handing back -- `Chat` warns about it instead.
    provider = cast(AnthropicProvider, chat_func().provider)

    turn = provider._as_turn(truncated_structured_message(), has_data_model=False)

    assert turn.text == '{"comments": [{"body": "trunc'
    assert turn.finish_reason == "max_tokens"


def test_tool_search_results_serialize_as_search_result_blocks():
    from chatlas._content import ContentToolRequest, ContentToolResult
    from chatlas.types import SearchResult, ToolSearchResults

    request = ContentToolRequest(id="toolu_1", name="search_documents", arguments={})
    result = ContentToolResult(
        value=ToolSearchResults(
            results=[SearchResult(id="c1", text="alpha", source="kb://a", title="A")]
        ),
        request=request,
    )
    block = AnthropicProvider._as_content_block(result, citations_enabled=True)
    assert block["type"] == "tool_result"
    (sr,) = block["content"]
    assert sr["type"] == "search_result"
    assert sr["source"] == "kb://a"
    assert sr["title"] == "A"
    assert sr["content"] == [{"type": "text", "text": "alpha"}]
    assert sr["citations"] == {"enabled": True}


def test_search_result_blocks_disable_citations_with_data_model():
    from chatlas._provider_anthropic import anthropic_search_result_blocks
    from chatlas.types import SearchResult

    (sr,) = anthropic_search_result_blocks(
        [SearchResult(id="c1", text="alpha")], citations_enabled=False
    )
    assert "citations" not in sr
    assert (
        sr["source"] == "c1" and sr["title"] == "c1"
    )  # required fields fall back to id


def test_anthropic_search_result_citation_becomes_document_source():
    from anthropic.types import CitationsSearchResultLocation, TextBlock
    from chatlas._provider_anthropic import anthropic_citations
    from chatlas.types import DocumentSource

    block = TextBlock(
        type="text",
        text="Streaming uses .stream().",
        citations=[
            CitationsSearchResultLocation(
                type="search_result_location",
                cited_text="Use .stream() for streaming.",
                source="kb://docs/streaming",
                title="Streaming",
                search_result_index=0,
                start_block_index=0,
                end_block_index=1,
            )
        ],
    )
    (citation,) = anthropic_citations(block)
    assert isinstance(citation.source, DocumentSource)
    assert citation.source.id == "kb://docs/streaming"
    assert citation.source.title == "Streaming"
    assert citation.grounded_span == "Streaming uses .stream()."
    assert citation.cited_quote == "Use .stream() for streaming."


def truncated_tool_stream() -> list:
    """A streamed tool call cut short by the `max_tokens` limit."""
    message = Message(
        id="msg_1",
        type="message",
        role="assistant",
        model="claude-haiku-5-5",
        content=[],
        stop_reason=None,
        stop_sequence=None,
        usage=Usage(input_tokens=1, output_tokens=1),
    )
    tool_use = ToolUseBlock(
        type="tool_use", id="toolu_1", name="_structured_tool_call", input={}
    )
    return [
        RawMessageStartEvent(type="message_start", message=message),
        RawContentBlockStartEvent(
            type="content_block_start", index=0, content_block=tool_use
        ),
        RawContentBlockDeltaEvent.model_validate(
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "input_json_delta", "partial_json": '{"data": {"na'},
            }
        ),
        RawContentBlockStopEvent(type="content_block_stop", index=0),
        RawMessageDeltaEvent.model_validate(
            {
                "type": "message_delta",
                "delta": {"stop_reason": "max_tokens", "stop_sequence": None},
                "usage": {"output_tokens": 5},
            }
        ),
    ]


def test_anthropic_truncated_streamed_tool_extraction_errors_helpfully():
    provider = cast(AnthropicProvider, chat_func().provider)
    completion = None
    for event in truncated_tool_stream():
        completion = provider.stream_merge_chunks(completion, event)

    with pytest.raises(ValueError, match="max_tokens"):
        provider.stream_turn(completion, has_data_model=True)


def test_anthropic_truncated_streamed_tool_call_still_errors():
    provider = cast(AnthropicProvider, chat_func().provider)
    completion = None
    for event in truncated_tool_stream():
        completion = provider.stream_merge_chunks(completion, event)

    with pytest.raises(ValueError, match="Invalid JSON input"):
        provider.stream_turn(completion, has_data_model=False)


def fallback_message(
    *, requested_model: str = "claude-fable-5", served_model: str = "claude-opus-4-8"
) -> "Message":
    """A response where a server-side refusal fallback swapped the serving model.

    https://platform.claude.com/docs/en/build-with-claude/refusals-and-fallback
    """
    return Message.construct(
        id="msg_1",
        type="message",
        role="assistant",
        model=requested_model,
        stop_reason="end_turn",
        stop_sequence=None,
        content=[
            TextBlock.construct(
                type="fallback",
                from_={"model": requested_model},
                to={"model": served_model},
            ),
            TextBlock(type="text", text="ok"),
        ],
        usage=Usage(input_tokens=1000, output_tokens=50),
    )


def test_anthropic_fallback_block_excluded_from_contents():
    provider = cast(AnthropicProvider, chat_func().provider)

    turn = provider._as_turn(fallback_message(), has_data_model=False)

    assert turn.text == "ok"
    assert len(turn.contents) == 1


def test_serving_model_prefers_last_fallback_blocks_to_model():
    assert serving_model(fallback_message()) == "claude-opus-4-8"

    no_fallback = Message.construct(
        id="msg_1",
        type="message",
        role="assistant",
        model="claude-fable-5",
        stop_reason="end_turn",
        stop_sequence=None,
        content=[TextBlock(type="text", text="hi")],
        usage=Usage(input_tokens=10, output_tokens=5),
    )
    assert serving_model(no_fallback) == "claude-fable-5"


def test_anthropic_value_cost_prices_fallback_at_serving_models_rate():
    provider = AnthropicProvider()

    completion = fallback_message()
    tokens = provider.value_tokens(completion)
    cost = provider.value_cost(completion, tokens, model=Model(name="claude-fable-5"))

    # opus-4-8 rates ($5/$25 per 1M), not fable-5's ($10/$50).
    assert cost == pytest.approx((1000 * 5 + 50 * 25) / 1e6)


def test_anthropic_message_params_convert_unsigned_thinking_blocks():
    from chatlas._content import ContentText, ContentThinking

    provider = AnthropicProvider(api_key="dummy")

    turns = [
        UserTurn("hi"),
        AssistantTurn([ContentThinking(thinking="hmm"), ContentText(text="hello")]),
        UserTurn("again"),
    ]
    messages = provider._as_message_params(turns)
    assert messages[1]["content"] == [
        {"text": "<thinking>\nhmm\n</thinking>\n", "type": "text"},
        {"text": "hello", "type": "text"},
    ]

    turns[1] = AssistantTurn(
        [
            ContentThinking(thinking="hmm", extra={"signature": "sig"}),
            ContentText(text="hello"),
        ]
    )
    messages = provider._as_message_params(turns)
    assert messages[1]["content"][0] == {
        "type": "thinking",
        "thinking": "hmm",
        "signature": "sig",
    }

    turns[1] = AssistantTurn([ContentThinking(thinking="hmm")])
    messages = provider._as_message_params(turns)
    assert len(messages) == 3
    assert messages[1]["content"] == [
        {"text": "<thinking>\nhmm\n</thinking>\n", "type": "text"}
    ]


def test_anthropic_as_turn_keeps_redacted_thinking_blocks():
    # https://docs.claude.com/en/docs/build-with-claude/extended-thinking#thinking-redaction
    from chatlas._content import ContentText, ContentThinking

    provider = AnthropicProvider(api_key="dummy")

    completion = Message(
        id="msg",
        type="message",
        role="assistant",
        model="claude-sonnet-4-5",
        content=[
            RedactedThinkingBlock(type="redacted_thinking", data="encrypted"),
            TextBlock(type="text", text="hello", citations=None),
        ],
        stop_reason="end_turn",
        stop_sequence=None,
        usage=Usage(input_tokens=1, output_tokens=1),
    )

    turn = provider._as_turn(completion)

    thinking = next(c for c in turn.contents if isinstance(c, ContentThinking))
    assert thinking.thinking == ""
    assert thinking.extra == {"redacted_data": "encrypted"}
    assert any(isinstance(c, ContentText) and c.text == "hello" for c in turn.contents)


def test_anthropic_message_params_replay_redacted_thinking_blocks():
    from chatlas._content import ContentText, ContentThinking

    provider = AnthropicProvider(api_key="dummy")

    turns = [
        UserTurn("hi"),
        AssistantTurn(
            [
                ContentThinking(thinking="", extra={"redacted_data": "encrypted"}),
                ContentText(text="hello"),
            ]
        ),
        UserTurn("again"),
    ]
    messages = provider._as_message_params(turns)

    assert messages[1]["content"] == [
        {"type": "redacted_thinking", "data": "encrypted"},
        {"text": "hello", "type": "text"},
    ]


def test_anthropic_cache_control_skips_redacted_thinking_blocks():
    from chatlas._content import ContentThinking

    provider = AnthropicProvider(api_key="dummy", cache="5m")

    turns = [
        UserTurn("hi"),
        AssistantTurn(
            [ContentThinking(thinking="", extra={"redacted_data": "encrypted"})]
        ),
    ]
    messages = provider._as_message_params(turns)
    assert "cache_control" not in messages[1]["content"][-1]


def test_anthropic_batch_submit_includes_tools_in_every_conversation():
    """A built-in tool must reach every conversation's request body, not just
    the first: `batch_submit()` used to hold the per-request `tools` list in
    a loop-local variable also named `tools`, shadowing the `tools` parameter
    from the second iteration onward."""
    provider = AnthropicProvider()
    tool = tool_web_search()

    mock_batch = MagicMock()
    mock_batch.model_dump.return_value = {"id": "batch_123"}
    provider._client.messages.batches.create = MagicMock(return_value=mock_batch)

    conversations: list[list[Turn]] = [
        [UserTurn("What's the capital of France?")],
        [UserTurn("What's the capital of Germany?")],
    ]
    provider.batch_submit(
        conversations,
        tools={tool.name: tool},
        model=Model(name="claude-sonnet-4-6"),
    )

    requests = provider._client.messages.batches.create.call_args.kwargs["requests"]
    assert len(requests) == 2
    for request in requests:
        assert request["params"]["tools"] == [tool.get_definition("anthropic")]


def structured_message(content: list, stop_reason: str = "end_turn") -> "Message":
    return Message.construct(
        id="msg_1",
        type="message",
        role="assistant",
        model="claude-haiku-5-5",
        stop_reason=stop_reason,
        stop_sequence=None,
        content=content,
        usage=None,
    )


def test_structured_text_beside_tool_use_stays_text():
    provider = cast(AnthropicProvider, chat_func().provider)
    msg = structured_message(
        [
            TextBlock(type="text", text="I'll look that up."),
            ToolUseBlock(
                type="tool_use",
                id="toolu_1",
                name="get_temp",
                input={"city": "Paris"},
            ),
        ],
        stop_reason="tool_use",
    )
    turn = provider._as_turn(msg, has_data_model=True)
    assert [type(c) for c in turn.contents] == [ContentText, ContentToolRequest]


def test_structured_json_beside_web_search_is_still_json():
    provider = cast(AnthropicProvider, chat_func().provider)
    msg = structured_message(
        [
            ServerToolUseBlock(
                type="server_tool_use",
                id="srvtoolu_1",
                name="web_search",
                input={"query": "weather in Paris"},
            ),
            WebSearchToolResultBlock(
                type="web_search_tool_result",
                tool_use_id="srvtoolu_1",
                content=[
                    WebSearchResultBlock(
                        type="web_search_result",
                        url="https://example.com",
                        title="Paris weather",
                        encrypted_content="x",
                        page_age=None,
                    )
                ],
            ),
            TextBlock(type="text", text='{"city": "Paris", "temp": 21}'),
        ]
    )
    turn = provider._as_turn(msg, has_data_model=True)
    assert any(
        isinstance(c, ContentJson) and c.value == {"city": "Paris", "temp": 21}
        for c in turn.contents
    )


def test_anthropic_legacy_structured_tool_rejects_string_encoded_data():
    """The legacy `_structured_tool_call` path already receives decoded tool
    arguments, so a `data` field holding a JSON-encoded *string* (instead of
    an object) means the model nested JSON-as-text -- it shouldn't be
    silently re-parsed and accepted."""
    provider = AnthropicProvider(api_key="dummy")
    msg = structured_message(
        [
            ToolUseBlock(
                type="tool_use",
                id="tool_1",
                name="_structured_tool_call",
                input={"data": '{"name": "Alex"}'},
            )
        ],
        stop_reason="tool_use",
    )

    with pytest.raises(StructuredOutputError):
        provider._as_turn(msg, has_data_model=True)


def test_anthropic_structured_tool_with_unparsed_input_is_structured_error():
    provider = AnthropicProvider(api_key="dummy")
    msg = structured_message(
        [
            ToolUseBlock.model_construct(
                type="tool_use",
                id="tool_1",
                name="_structured_tool_call",
                input='{"data": {"name": "Al',
            )
        ],
        stop_reason="tool_use",
    )

    with pytest.raises(StructuredOutputError) as exc_info:
        provider._as_turn(msg, has_data_model=True)
    assert exc_info.value.reply == '{"data": {"name": "Al'


class Section(BaseModel):
    title: str
    subsections: list["Section"] = []


CIRCULAR_SCHEMA_ERROR = (
    "output_config.format.schema: Invalid schema: Circular reference detected "
    "in schema definitions: Section -> Section."
)
FORCED_TOOL_ERROR = 'tool_choice: type "tool" and "any" are not supported for this model.'


def bad_request(message: str):
    import anthropic

    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    body = {"type": "error", "error": {"type": "invalid_request_error", "message": message}}
    return anthropic.BadRequestError(
        f"Error code: 400 - {body}",
        response=httpx2.Response(400, request=request),
        body=body,
    )


def extraction_message(data: dict) -> "Message":
    msg = structured_message(
        [
            ToolUseBlock(
                type="tool_use",
                id="toolu_1",
                name="_structured_tool_call",
                input={"data": data},
            )
        ],
        stop_reason="tool_use",
    )
    msg.usage = Usage(input_tokens=1, output_tokens=1)
    return msg


def scripted_create(*outcomes):
    """A `messages.create` replacement that raises or returns `outcomes` in order."""
    calls: list[dict] = []

    def create(**kwargs):
        calls.append(kwargs)
        outcome = outcomes[min(len(calls), len(outcomes)) - 1]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    return create, calls


def test_native_schema_rejection_falls_back_to_forced_tool():
    chat = ChatAnthropic(model="claude-sonnet-4-6")
    create, calls = scripted_create(
        bad_request(CIRCULAR_SCHEMA_ERROR),
        extraction_message({"title": "Intro"}),
    )
    with patch.object(chat.provider._client.messages, "create", side_effect=create):  # type: ignore[attr-defined]
        assert chat.chat_structured("Intro", data_model=Section) == Section(title="Intro")
        assert "output_config" in calls[0]
        assert calls[1]["tool_choice"] == {"type": "tool", "name": "_structured_tool_call"}
        assert "output_config" not in calls[1]

        chat.chat_structured("Intro", data_model=Section)
    assert len(calls) == 3
    assert calls[2]["tool_choice"]["type"] == "tool"


def test_forced_rejection_falls_back_to_unforced_with_instruction():
    from chatlas._structured_output import fallback_instruction

    instruction = fallback_instruction("_structured_tool_call")

    chat = ChatAnthropic(model="claude-sonnet-5-5", system_prompt="Be terse.")
    create, calls = scripted_create(
        bad_request(CIRCULAR_SCHEMA_ERROR),
        bad_request(FORCED_TOOL_ERROR),
        extraction_message({"title": "Intro"}),
    )
    with patch.object(chat.provider._client.messages, "create", side_effect=create):  # type: ignore[attr-defined]
        assert chat.chat_structured("Intro", data_model=Section) == Section(title="Intro")
    assert len(calls) == 3
    unforced = calls[2]
    assert "tool_choice" not in unforced
    assert "output_config" not in unforced
    assert [t["name"] for t in unforced["tools"]] == ["_structured_tool_call"]
    assert unforced["system"][0]["text"] == "Be terse."
    assert unforced["system"][-1] == {"type": "text", "text": instruction}
    # The instruction is only part of the request, never the conversation.
    assert all(instruction not in str(t) for t in chat.get_turns(include_system_prompt=True))


def test_unforced_instruction_with_string_system_kwarg():
    from chatlas._structured_output import fallback_instruction

    instruction = fallback_instruction("_structured_tool_call")

    provider = cast(AnthropicProvider, ChatAnthropic(model="claude-sonnet-5-5").provider)
    model = Model(name="claude-sonnet-5-5", structured_output_mode="tool")
    provider._structured_output.fall_back(
        "forced_tool", model, Person, FORCED_TOOL_ERROR
    )
    args = provider._chat_perform_args(
        stream=False,
        turns=[UserTurn(["John, 42"])],
        tools={},
        data_model=Person,
        kwargs={"system": "Be terse."},
        model=model,
    )
    assert args["system"] == [
        {"type": "text", "text": "Be terse."},
        {"type": "text", "text": instruction},
    ]


def test_unforced_rung_drops_a_tool_choice_kwarg():
    provider = cast(AnthropicProvider, ChatAnthropic(model="claude-sonnet-5-5").provider)
    model = Model(name="claude-sonnet-5-5", structured_output_mode="tool")
    provider._structured_output.fall_back(
        "forced_tool", model, Person, FORCED_TOOL_ERROR
    )
    args = provider._chat_perform_args(
        stream=False,
        turns=[UserTurn(["John, 42"])],
        tools={},
        data_model=Person,
        kwargs={"tool_choice": {"type": "any"}},
        model=model,
    )
    assert "tool_choice" not in args


def test_batch_requests_carry_the_system_prompt():
    chat = ChatAnthropic(model="claude-sonnet-5-5", system_prompt="Be terse.")
    provider = cast(AnthropicProvider, chat.provider)
    model = Model(name="claude-sonnet-5-5", structured_output_mode="tool")
    provider._structured_output.fall_back(
        "forced_tool", model, Person, FORCED_TOOL_ERROR
    )
    turns = [*chat.get_turns(include_system_prompt=True), UserTurn(["John, 42"])]
    with patch.object(provider._client.messages.batches, "create") as create:
        provider.batch_submit([turns], data_model=Person, model=model)
    (request,) = create.call_args.kwargs["requests"]
    system = request["params"]["system"]
    assert [block["text"] for block in system] == [
        "Be terse.",
        fallback_instruction("_structured_tool_call"),
    ]


def test_unrelated_bad_request_is_not_retried():
    import anthropic

    chat = ChatAnthropic(model="claude-sonnet-5-5")
    create, calls = scripted_create(bad_request("max_tokens: must be greater than 0"))
    with patch.object(chat.provider._client.messages, "create", side_effect=create):  # type: ignore[attr-defined]
        with pytest.raises(anthropic.BadRequestError, match="max_tokens"):
            chat.chat_structured("Intro", data_model=Section)
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_async_native_schema_rejection_falls_back():
    chat = ChatAnthropic(model="claude-sonnet-4-6")
    create, calls = scripted_create(
        bad_request(CIRCULAR_SCHEMA_ERROR),
        extraction_message({"title": "Intro"}),
    )

    async def acreate(**kwargs):
        return create(**kwargs)

    with patch.object(chat.provider._async_client.messages, "create", side_effect=acreate):  # type: ignore[attr-defined]
        result = await chat.chat_structured_async("Intro", data_model=Section)
    assert result == Section(title="Intro")
    assert len(calls) == 2
    assert calls[1]["tool_choice"]["type"] == "tool"


def test_prose_reply_raises_clear_error():
    provider = cast(AnthropicProvider, chat_func().provider)
    msg = structured_message([TextBlock(type="text", text="Glad it's sunny!")])
    with pytest.raises(StructuredOutputError, match="Glad it's sunny"):
        provider._as_turn(msg, has_data_model=True)


@pytest.mark.vcr
def test_recursive_schema_falls_back_to_tool_call():
    chat = ChatAnthropic(model="claude-sonnet-5-5")
    result = chat.chat_structured(
        "Outline: 1. Intro (1.1 Motivation, 1.2 Scope), 2. Methods.",
        data_model=Section,
    )
    assert result.subsections


@pytest.mark.vcr
def test_stream_recursive_schema_falls_back_to_tool_call():
    chat = ChatAnthropic(model="claude-sonnet-5-5")
    with pytest.warns(UserWarning, match="can.t stream"):
        chunks = list(
            chat.stream(
                "Outline: 1. Intro (1.1 Motivation, 1.2 Scope), 2. Methods.",
                data_model=Section,
            )
        )
    section = Section.model_validate_json("".join(chunks))
    assert section.subsections


def test_anthropic_non_claude_name_starts_at_tool_call():
    provider = cast(AnthropicProvider, ChatAnthropic(model="deepseek-chat").provider)
    args = provider._chat_perform_args(
        stream=False,
        turns=[UserTurn(["John, 42"])],
        tools={},
        data_model=Person,
        model=Model(name="deepseek-chat"),
    )
    assert "output_config" not in args
    assert args["tool_choice"] == {"type": "tool", "name": "_structured_tool_call"}


def test_bad_request_without_api_message_still_falls_back():
    # anthropic SDK 1.x errors have no `api_message`.
    err = bad_request(CIRCULAR_SCHEMA_ERROR)
    if hasattr(err, "api_message"):
        del err.api_message
    chat = ChatAnthropic(model="claude-sonnet-4-6")
    create, calls = scripted_create(err, extraction_message({"title": "Intro"}))
    with patch.object(chat.provider._client.messages, "create", side_effect=create):  # type: ignore[attr-defined]
        assert chat.chat_structured("Intro", data_model=Section) == Section(title="Intro")
    assert len(calls) == 2
