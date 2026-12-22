import copy
import re
import tempfile
import warnings

import pytest
from chatlas import (
    AssistantTurn,
    Chat,
    ChatAnthropic,
    ChatOpenAI,
    ChatOpenAICompletions,
    ContentToolRequest,
    ContentToolResult,
    ToolRejectError,
    Turn,
    UserTurn,
)
from chatlas._chat import ToolFailureWarning, finalize_assistant_turn
from chatlas._provider import ModelInfo
from chatlas.types import ContentImageInline, ContentText
from pydantic import BaseModel


def rich_tool_history() -> tuple[list[Turn], ContentToolResult]:
    request = ContentToolRequest(id="plot-1", name="plot", arguments={})
    image = ContentImageInline(data="aGVsbG8=", image_content_type="image/png")
    result = ContentToolResult(
        value=[ContentText(text="Chart displayed."), image],
        model_format="as_is",
        request=request,
    )
    return (
        [
            UserTurn("plot the data"),
            AssistantTurn([request]),
            UserTurn([result]),
            AssistantTurn("The chart is ready."),
        ],
        result,
    )


def assert_rich_tool_result_expanded(turns: list[Turn]) -> None:
    result_turn = turns[2]
    assert isinstance(result_turn, UserTurn)
    assert any(isinstance(x, ContentImageInline) for x in result_turn.contents)
    assert any(
        isinstance(x, ContentText) and x.text == '<tool-contents call-id="plot-1">'
        for x in result_turn.contents
    )


@pytest.mark.vcr
def test_simple_batch_chat():
    chat = ChatOpenAI(model="gpt-5.4")
    response = chat.chat("What's 1 + 1. Just give me the answer, no punctuation")
    assert str(response) == "2"


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_simple_async_batch_chat():
    chat = ChatOpenAI(model="gpt-5.4")
    response = await chat.chat_async(
        "What's 1 + 1. Just give me the answer, no punctuation",
    )
    assert "2" == await response.get_content()


@pytest.mark.vcr
def test_simple_streaming_chat():
    chat = ChatOpenAI(model="gpt-5.4")
    res = chat.stream(
        """
        What are the canonical colors of the ROYGBIV rainbow?
        Put each colour on its own line. Don't use punctuation.
    """
    )
    chunks = [chunk for chunk in res]
    assert len(chunks) > 2
    result = "".join(chunks)
    res = re.sub(r"\s+", "", result).lower()
    assert res == "redorangeyellowgreenblueindigoviolet"
    turn = chat.get_last_turn()
    assert turn is not None
    res = re.sub(r"\s+", "", turn.text).lower()
    assert res == "redorangeyellowgreenblueindigoviolet"


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_simple_streaming_chat_async():
    chat = ChatOpenAI(model="gpt-5.4")
    res = await chat.stream_async(
        """
        What are the canonical colors of the ROYGBIV rainbow?
        Put each colour on its own line. Don't use punctuation.
    """
    )
    chunks = [chunk async for chunk in res]
    assert len(chunks) > 2
    result = "".join(chunks)
    rainbow_re = "^red *\norange *\nyellow *\ngreen *\nblue *\nindigo *\nviolet *\n?$"
    assert re.match(rainbow_re, result.lower())
    turn = chat.get_last_turn()
    assert turn is not None
    assert re.match(rainbow_re, turn.text.lower())


def test_model_property_get_and_set():
    chat = ChatOpenAI(model="gpt-4o")
    assert chat.model == "gpt-4o"

    # The model name is intentionally not validated.
    chat.model = "some-unvalidated-model"
    assert chat.model == "some-unvalidated-model"


def test_basic_repr(snapshot):
    chat = ChatOpenAI(
        model="gpt-5.4",
        system_prompt="You're a helpful assistant that returns very minimal output",
    )
    chat.set_turns(
        [
            UserTurn("What's 1 + 1? What's 1 + 2?"),
            AssistantTurn("2  3", tokens=(15, 5, 5), cost=0.001),
        ]
    )
    assert snapshot == repr(chat)


def test_basic_str(snapshot):
    chat = ChatOpenAI(
        model="gpt-5.4",
        system_prompt="You're a helpful assistant that returns very minimal output",
    )
    chat.set_turns(
        [
            UserTurn("What's 1 + 1? What's 1 + 2?"),
            AssistantTurn("2  3", tokens=(15, 5, 0), cost=0.001),
        ]
    )
    assert snapshot == str(chat)


def test_basic_export(snapshot):
    chat = ChatOpenAI(
        system_prompt="You're a helpful assistant that returns very minimal output",
    )
    chat.set_turns(
        [
            UserTurn("What's 1 + 1? What's 1 + 2?"),
            AssistantTurn("2  3", tokens=(15, 5, 0)),
        ]
    )
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpfile = tmpdir + "/chat.html"
        chat.export(tmpfile, title="My Chat")
        with open(tmpfile, "r") as f:
            assert snapshot == f.read()


def test_export_writes_utf8(monkeypatch):
    # `Chat.export()` must write the transcript as UTF-8 regardless of the
    # platform's default locale encoding, otherwise non-ASCII turn content
    # raises UnicodeEncodeError instead of exporting successfully.
    text = "Wie heißt die Hauptstadt? 中文测试 café"
    chat = ChatOpenAI(
        system_prompt="You're a helpful assistant that returns very minimal output",
    )
    chat.set_turns(
        [
            UserTurn(text),
            AssistantTurn(text, tokens=(15, 5, 0)),
        ]
    )

    real_open = open

    def open_using_locale_default(file, mode="r", *args, encoding=None, **kwargs):
        # Simulate a non-UTF-8 preferred locale encoding by falling back to
        # latin-1 whenever the caller doesn't pass an explicit encoding.
        if "b" not in mode and encoding is None:
            encoding = "latin-1"
        return real_open(file, mode, *args, encoding=encoding, **kwargs)

    monkeypatch.setattr("chatlas._chat.open", open_using_locale_default, raising=False)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmpfile = tmpdir + "/chat.md"
        chat.export(tmpfile)
        with open(tmpfile, "r", encoding="utf-8") as f:
            assert text in f.read()


@pytest.mark.vcr
def test_chat_structured():
    chat = ChatOpenAI(model="gpt-5.4")

    class Person(BaseModel):
        name: str
        age: int

    data = chat.chat_structured("John, age 15, won first prize", data_model=Person)
    assert data == Person(name="John", age=15)


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_chat_structured_async():
    chat = ChatOpenAI(model="gpt-5.4")

    class Person(BaseModel):
        name: str
        age: int

    data = await chat.chat_structured_async(
        "John, age 15, won first prize", data_model=Person
    )
    assert data == Person(name="John", age=15)


@pytest.mark.vcr
def test_stream_with_data_model():
    from unittest.mock import patch

    from chatlas._content import ContentJson

    chat = ChatOpenAI(model="gpt-5.4")

    class Person(BaseModel):
        name: str
        age: int

    with patch.object(
        chat.provider, "chat_perform", wraps=chat.provider.chat_perform
    ) as perform:
        chunks = list(chat.stream("John, age 15, won first prize", data_model=Person))
    assert perform.call_args.kwargs["stream"] is True

    result = "".join(chunks)
    person = Person.model_validate_json(result)
    assert person == Person(name="John", age=15)

    # Verify the last turn contains ContentJson with the structured data
    turn = chat.get_last_turn()
    assert turn is not None
    assert len(turn.contents) == 1
    assert isinstance(turn.contents[0], ContentJson)
    assert turn.contents[0].value == {"name": "John", "age": 15}


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_stream_async_with_data_model():
    from chatlas._content import ContentJson

    chat = ChatOpenAI(model="gpt-5.4")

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

    # Verify the last turn contains ContentJson with the structured data
    turn = chat.get_last_turn()
    assert turn is not None
    assert len(turn.contents) == 1
    assert isinstance(turn.contents[0], ContentJson)
    assert turn.contents[0].value == {"name": "John", "age": 15}


@pytest.mark.vcr
def test_last_turn_retrieval():
    chat = ChatOpenAI(model="gpt-5.4")
    assert chat.get_last_turn(role="user") is None
    assert chat.get_last_turn(role="assistant") is None

    chat.chat("Hi")
    user_turn = chat.get_last_turn(role="user")
    assert user_turn is not None and user_turn.role == "user"
    turn = chat.get_last_turn(role="assistant")
    assert turn is not None and turn.role == "assistant"


def test_system_prompt_retrieval():
    chat1 = ChatOpenAI()
    assert chat1.system_prompt is None
    assert chat1.get_last_turn(role="system") is None

    chat2 = ChatOpenAI(system_prompt="You are from New Zealand")
    assert chat2.system_prompt == "You are from New Zealand"
    turn = chat2.get_last_turn(role="system")
    assert turn is not None and turn.text == "You are from New Zealand"


def test_modify_system_prompt():
    chat = ChatOpenAI()
    chat.set_turns(
        [
            UserTurn("Hi"),
            AssistantTurn("Hello"),
        ]
    )

    # NULL -> NULL
    chat.system_prompt = None
    assert chat.system_prompt is None

    # NULL -> string
    chat.system_prompt = "x"
    assert chat.system_prompt == "x"

    # string -> string
    chat.system_prompt = "y"
    assert chat.system_prompt == "y"

    # string -> NULL
    chat.system_prompt = None
    assert chat.system_prompt is None


@pytest.mark.vcr
def test_json_serialize():
    chat = ChatOpenAI(model="gpt-5.4")
    chat.chat("Tell me a short joke", echo="none")
    turns = chat.get_turns()
    turns_json = [x.model_dump_json() for x in turns]
    turns_restored = [Turn.model_validate_json(x) for x in turns_json]

    assert len(turns) == 2
    # Verify correct types were restored
    assert type(turns_restored[0]) == type(turns[0])
    assert type(turns_restored[1]) == type(turns[1])

    # Completion objects, at least of right now, aren't included in the JSON
    # Need to create new turn without completion for comparison
    turns_for_comparison = [turns[0]]
    if isinstance(turns[1], AssistantTurn):
        turns_for_comparison.append(
            AssistantTurn(
                turns[1].contents,
                tokens=turns[1].tokens,
                finish_reason=turns[1].finish_reason,
                completion=None,
                cost=turns[1].cost,
            )
        )
    else:
        turns_for_comparison.append(turns[1])
    assert turns_for_comparison == turns_restored


def test_chat_normalizes_rich_tool_results_only_for_provider(monkeypatch):
    history, result = rich_tool_history()
    chat = ChatAnthropic(model="claude-sonnet-4-5", api_key="dummy")
    chat.set_turns(history)
    provider_turns: list[Turn] | None = None

    def chat_perform_mock(*, turns: list[Turn], **_kwargs: object) -> object:
        nonlocal provider_turns
        provider_turns = turns
        return object()

    def value_turn_mock(
        _completion: object, has_data_model: bool, turns: list[Turn]
    ) -> AssistantTurn:
        assert has_data_model is False
        assert turns is provider_turns
        return AssistantTurn("done")

    monkeypatch.setattr(chat.provider, "chat_perform", chat_perform_mock)
    monkeypatch.setattr(chat.provider, "value_turn", value_turn_mock)

    chat.chat("What does it show?", stream=False, echo="none")

    assert provider_turns is not None
    assert_rich_tool_result_expanded(provider_turns)

    stored_result_turn = chat.get_turns()[2]
    assert isinstance(stored_result_turn, UserTurn)
    assert stored_result_turn.contents == [result]


@pytest.mark.asyncio
async def test_chat_async_normalizes_rich_tool_results_only_for_provider(monkeypatch):
    history, result = rich_tool_history()
    chat = ChatAnthropic(model="claude-sonnet-4-5", api_key="dummy")
    chat.set_turns(history)
    provider_turns: list[Turn] | None = None

    async def chat_perform_async_mock(
        *, turns: list[Turn], **_kwargs: object
    ) -> object:
        nonlocal provider_turns
        provider_turns = turns
        return object()

    def value_turn_mock(
        _completion: object, has_data_model: bool, turns: list[Turn]
    ) -> AssistantTurn:
        assert has_data_model is False
        assert turns is provider_turns
        return AssistantTurn("done")

    monkeypatch.setattr(chat.provider, "chat_perform_async", chat_perform_async_mock)
    monkeypatch.setattr(chat.provider, "value_turn", value_turn_mock)

    await chat.chat_async("What does it show?", stream=False, echo="none")

    assert provider_turns is not None
    assert_rich_tool_result_expanded(provider_turns)

    stored_result_turn = chat.get_turns()[2]
    assert isinstance(stored_result_turn, UserTurn)
    assert stored_result_turn.contents == [result]


def test_request_hooks_fire_once_without_tools(monkeypatch):
    chat = ChatAnthropic(model="claude-sonnet-4-5", api_key="dummy")

    def chat_perform_mock(*, turns: list[Turn], **_kwargs: object) -> object:
        return object()

    def value_turn_mock(
        _completion: object, has_data_model: bool, turns: list[Turn]
    ) -> AssistantTurn:
        return AssistantTurn("Hi there.")

    monkeypatch.setattr(chat.provider, "chat_perform", chat_perform_mock)
    monkeypatch.setattr(chat.provider, "value_turn", value_turn_mock)

    start_calls: list[list[Turn]] = []
    end_calls: list[AssistantTurn] = []
    chat.on_request_start(start_calls.append)
    chat.on_request_end(end_calls.append)

    chat.chat("Hi", stream=False, echo="none")

    assert len(start_calls) == 1
    assert len(end_calls) == 1

    turns = start_calls[0]
    assert isinstance(turns[-1], UserTurn)
    assert turns[-1].text == "Hi"

    assert end_calls[0] is chat.get_last_turn(role="assistant")


@pytest.mark.asyncio
async def test_request_hooks_fire_once_without_tools_async(monkeypatch):
    chat = ChatAnthropic(model="claude-sonnet-4-5", api_key="dummy")

    async def chat_perform_async_mock(
        *, turns: list[Turn], **_kwargs: object
    ) -> object:
        return object()

    def value_turn_mock(
        _completion: object, has_data_model: bool, turns: list[Turn]
    ) -> AssistantTurn:
        return AssistantTurn("Hi there.")

    monkeypatch.setattr(chat.provider, "chat_perform_async", chat_perform_async_mock)
    monkeypatch.setattr(chat.provider, "value_turn", value_turn_mock)

    start_calls: list[list[Turn]] = []
    end_calls: list[AssistantTurn] = []

    async def on_request_start(turns: list[Turn]) -> None:
        start_calls.append(turns)

    async def on_request_end(turn: AssistantTurn) -> None:
        end_calls.append(turn)

    chat.on_request_start(on_request_start)
    chat.on_request_end(on_request_end)

    await chat.chat_async("Hi", stream=False, echo="none")

    assert len(start_calls) == 1
    assert len(end_calls) == 1

    turns = start_calls[0]
    assert isinstance(turns[-1], UserTurn)
    assert turns[-1].text == "Hi"

    assert end_calls[0] is chat.get_last_turn(role="assistant")


def test_on_request_start_can_rewrite_history_before_next_request(monkeypatch):
    chat = ChatAnthropic(model="claude-sonnet-4-5", api_key="dummy")

    def get_weather(city: str) -> str:
        "Get the weather for a city"
        return "sunny"

    chat.register_tool(get_weather)

    chat.set_turns(
        [
            UserTurn("irrelevant old message"),
            AssistantTurn("irrelevant old reply"),
        ]
    )

    request_count = 0
    captured_turns: list[list[Turn]] = []

    def chat_perform_mock(*, turns: list[Turn], **_kwargs: object) -> object:
        captured_turns.append(turns)
        return object()

    def value_turn_mock(
        _completion: object, has_data_model: bool, turns: list[Turn]
    ) -> AssistantTurn:
        if request_count == 1:
            request = ContentToolRequest(
                id="call-1", name="get_weather", arguments={"city": "NYC"}
            )
            return AssistantTurn([request])
        return AssistantTurn("It's sunny.")

    monkeypatch.setattr(chat.provider, "chat_perform", chat_perform_mock)
    monkeypatch.setattr(chat.provider, "value_turn", value_turn_mock)

    def on_request_start(turns: list[Turn]) -> None:
        nonlocal request_count
        request_count += 1
        # Keep the assistant turn that made the pending tool call, so the
        # tool result still has its matching request.
        if request_count == 2:
            request_turn = chat.get_last_turn(role="assistant")
            assert request_turn is not None
            chat.set_turns([UserTurn("What's the weather in NYC?"), request_turn])

    chat.on_request_start(on_request_start)

    chat.chat("What's the weather in NYC?", stream=False, echo="none")

    assert request_count == 2
    assert len(captured_turns) == 2

    assert len(captured_turns[0]) == 3

    second_request_turns = captured_turns[1]
    assert len(second_request_turns) == 3

    assert isinstance(second_request_turns[0], UserTurn)
    assert second_request_turns[0].text == "What's the weather in NYC?"

    request_turn = second_request_turns[1]
    assert isinstance(request_turn, AssistantTurn)
    assert any(
        isinstance(x, ContentToolRequest) and x.id == "call-1"
        for x in request_turn.contents
    )

    assert any(
        isinstance(x, ContentToolResult) for x in second_request_turns[-1].contents
    )


# Chat can be deepcopied/forked
@pytest.mark.vcr
def test_deepcopy_chat():
    import copy

    chat = ChatOpenAI(model="gpt-5.4")
    chat.chat("Hi", echo="none")
    chat_fork = copy.deepcopy(chat)

    assert len(chat.get_turns()) == 2
    assert len(chat_fork.get_turns()) == 2

    chat_fork.chat("Bye", echo="none")

    assert len(chat.get_turns()) == 2
    assert len(chat_fork.get_turns()) == 4


@pytest.mark.vcr
def test_chat_callbacks():
    chat = ChatOpenAI(model="gpt-5.4")

    def test_tool(user: str) -> str:
        "Find out a user's favorite color"
        return "red"

    chat.register_tool(test_tool)

    last_request = None
    cb_count_request = 0
    cb_count_result = 0

    def on_tool_request(request: ContentToolRequest):
        nonlocal cb_count_request, last_request
        cb_count_request += 1
        assert isinstance(request, ContentToolRequest)
        assert request.name == "test_tool"
        last_request = request

    def on_tool_result(result: ContentToolResult):
        nonlocal cb_count_result, last_request
        cb_count_result += 1
        assert isinstance(result, ContentToolResult)
        assert result.request == last_request

    chat.on_tool_request(on_tool_request)
    chat.on_tool_result(on_tool_result)

    request_turns: list[list[Turn]] = []
    end_turns: list[AssistantTurn] = []
    chat.on_request_start(request_turns.append)
    chat.on_request_end(end_turns.append)

    chat.chat("What are Joe and Hadley's favorite colors?")

    assert cb_count_request == 2
    assert cb_count_result == 2

    # One request makes both (parallel) tool calls, one more answers.
    assert len(request_turns) == 2
    assert len(end_turns) == 2
    assert all(isinstance(turn, AssistantTurn) for turn in end_turns)

    assert isinstance(request_turns[0][-1], UserTurn)
    assert isinstance(request_turns[1][-1], UserTurn)
    assert request_turns[1][-1] is not request_turns[0][-1]
    assert any(isinstance(x, ContentToolResult) for x in request_turns[1][-1].contents)

    assert request_turns[1][:-1] == chat.get_turns()[:2]


@pytest.mark.vcr
@pytest.mark.filterwarnings("ignore", category=ToolFailureWarning)
def test_chat_tool_request_reject():
    chat = ChatOpenAI(model="gpt-4.1")

    def test_tool(user: str) -> str:
        "Find out a user's favorite color"
        return "red"

    chat.register_tool(test_tool)

    def on_tool_request(request: ContentToolRequest):
        if request.arguments["user"] == "Joe":
            raise ToolRejectError("Joe denied the request.")

    chat.on_tool_request(on_tool_request)

    response = chat.chat(
        "What are Joe and Hadley's favorite colors? ",
        "Write 'Joe ____ Hadley ____'. Use 'unknown' if you don't know. ",
        "Don't ever include punctuation in your answers.",
    )

    assert str(response).lower() == "joe unknown hadley red"


@pytest.mark.vcr
@pytest.mark.filterwarnings("ignore", category=ToolFailureWarning)
def test_chat_tool_request_reject2(capsys):
    chat = ChatOpenAI(model="gpt-4.1")

    def test_tool(user: str) -> str:
        "Find out a user's favorite color"
        if "joe" in user.lower():
            raise ToolRejectError("Joe denied the request.")
        return "red"

    chat.register_tool(test_tool)

    response = chat.chat(
        "What are Joe and Hadley's favorite colors? ",
        "Write 'Joe ____ Hadley ____'. Use 'unknown' if you don't know. ",
        "Don't ever include punctuation in your answers.",
    )

    assert str(response).lower() == "joe unknown hadley red"
    assert "Joe denied the request." in capsys.readouterr().out


def test_get_cost():
    chat = ChatOpenAI(api_key="fake_key")
    chat.set_turns(
        [
            UserTurn("Hi"),
            AssistantTurn("Hello", tokens=(2, 10, 2)),
            UserTurn("Hi"),
            AssistantTurn("Hello", tokens=(14, 10, 2)),
        ]
    )

    with pytest.raises(
        ValueError,
        match=re.escape(
            "Expected `include` to be one of 'all' or 'last', not 'bad_option'"
        ),
    ):
        chat.get_cost(include="bad_option")  # type: ignore

    # Checking that these have the right form vs. the actual calculation because the price may change
    cost = chat.get_cost(include="all")
    assert isinstance(cost, float)
    assert cost > 0

    last = chat.get_cost(include="last")
    assert isinstance(last, float)
    assert last > 0

    assert cost > last

    # User-specified cost values
    byoc = (2.0, 3.0, 0.1)

    expected_cost = (
        (10 * byoc[1] / 1e6) + (2 * byoc[0] / 1e6) + (2 * byoc[2] / 1e6)
    ) + ((10 * byoc[1] / 1e6) + (14 * byoc[0] / 1e6) + (2 * byoc[2] / 1e6))
    cost2 = chat.get_cost(include="all", token_price=byoc)
    assert cost2 == expected_cost

    # get_cost(include="last") returns the full cost of the last assistant turn
    # Last turn has tokens=(14, 10, 2) -> input=14, output=10, cached=2
    last_expected_cost = (
        (14 * byoc[0] / 1e6) + (10 * byoc[1] / 1e6) + (2 * byoc[2] / 1e6)
    )
    last2 = chat.get_cost(include="last", token_price=byoc)
    assert last2 == last_expected_cost

    chat2 = ChatOpenAI(api_key="fake_key", model="BADBAD")
    chat2.set_turns(
        [
            UserTurn("Hi"),
            AssistantTurn("Hello", tokens=(2, 10, 0)),
            UserTurn("Hi"),
            AssistantTurn("Hello", tokens=(14, 10, 0)),
        ]
    )
    with pytest.raises(
        KeyError,
        match="We could not locate pricing information for model 'BADBAD' from provider 'OpenAI'. If you know the pricing for this model, specify it in `token_price`.",
    ):
        chat2.get_cost(include="all")


def test_get_cost_uses_long_prompt_tier_above_threshold():
    # gpt-5.4 bills more per token once a request's prompt exceeds 272k tokens,
    # and get_cost() must judge that threshold per turn, not by cumulative use.
    chat = ChatOpenAI(api_key="fake_key", model="gpt-5.4")

    chat.set_turns(
        [UserTurn("Hi"), AssistantTurn("Hello", tokens=(272_000, 10, 0))]
    )
    below_cost = chat.get_cost(include="last")

    chat.set_turns(
        [UserTurn("Hi"), AssistantTurn("Hello", tokens=(272_001, 10, 0))]
    )
    above_cost = chat.get_cost(include="last")

    # A 1-token difference in prompt size crosses the threshold, so the
    # higher-tier cost must be noticeably more than the base rate.
    assert above_cost > below_cost * 1.5


def test_get_cost_judges_long_prompt_threshold_per_request():
    # Two turns that are each below gpt-5.4's 272k-token threshold must each
    # cost at the base rate, even though their combined prompt size exceeds
    # it: the threshold is judged per request, not by cumulative use.
    chat = ChatOpenAI(api_key="fake_key", model="gpt-5.4")
    chat.set_turns(
        [
            UserTurn("Hi"),
            AssistantTurn("Hello", tokens=(150_000, 10, 0)),
            UserTurn("Hi"),
            AssistantTurn("Hello", tokens=(150_000, 10, 0)),
        ]
    )

    last_turn_cost = chat.get_cost(include="last")
    total_cost = chat.get_cost(include="all")

    # If a regression summed tokens across turns before judging the
    # threshold, the second (identical) turn would be billed at the much
    # higher long-prompt rate instead of matching the first.
    assert total_cost == pytest.approx(last_turn_cost * 2)


def chat_with_listing(
    monkeypatch: pytest.MonkeyPatch, model: str, models: list[ModelInfo]
) -> tuple[Chat, list[int]]:
    """A chat whose provider lists `models`, plus a counter of listing calls."""
    chat = ChatOpenAI(model=model, api_key="not-used")
    calls: list[int] = []

    def list_models() -> list[ModelInfo]:
        calls.append(1)
        return models

    monkeypatch.setattr(chat.provider, "list_models", list_models)
    return chat, calls


def test_get_max_context_length(monkeypatch):
    chat, calls = chat_with_listing(
        monkeypatch,
        "claude-sonnet-4-5",
        [
            {"id": "claude-opus-4-1", "max_context_length": 200_000},
            {"id": "claude-sonnet-4-5-20250929", "max_context_length": 1_000_000},
        ],
    )

    # Matches a dated snapshot, and only lists models once.
    assert chat.get_max_context_length() == 1_000_000
    assert chat.get_max_context_length() == 1_000_000
    assert len(calls) == 1


def test_get_max_context_length_matches_google_resource_prefix(monkeypatch):
    """Google lists a model as `models/<id>`, while `.model` holds the bare
    id, as users pass it to the `Chat` constructor (#1089)."""
    chat, _ = chat_with_listing(
        monkeypatch,
        "gemini-2.5-flash",
        [{"id": "models/gemini-2.5-flash", "max_context_length": 1_048_576}],
    )

    assert chat.get_max_context_length() == 1_048_576


def test_get_max_context_length_unknown_model_returns_none(monkeypatch):
    chat, _ = chat_with_listing(
        monkeypatch, "not-a-real-model", [{"id": "claude-opus-4-1"}]
    )

    assert chat.get_max_context_length() is None


def test_get_max_context_length_model_missing_field_returns_none(monkeypatch):
    chat, _ = chat_with_listing(
        monkeypatch, "claude-opus-4-1", [{"id": "claude-opus-4-1"}]
    )

    assert chat.get_max_context_length() is None


def test_get_max_context_length_unsupported_provider_returns_none(monkeypatch):
    chat = ChatOpenAI(model="some-model", api_key="not-used")
    calls: list[int] = []

    def list_models() -> list[ModelInfo]:
        calls.append(1)
        raise NotImplementedError(".list_models() is not supported.")

    monkeypatch.setattr(chat.provider, "list_models", list_models)

    assert chat.get_max_context_length() is None
    # A failed listing isn't cached, so a later call retries it.
    assert chat.get_max_context_length() is None
    assert len(calls) == 2


# -----------------------------------------------------------------------------
# Tests for repr formatting
# -----------------------------------------------------------------------------


def test_turn_repr_user():
    """Test that UserTurn repr shows content without header."""
    turn = UserTurn("Hello, world!")
    assert repr(turn) == "Hello, world!"


def test_turn_repr_system():
    """Test that SystemTurn repr shows content without header."""
    from chatlas import SystemTurn

    turn = SystemTurn("You are a helpful assistant.")
    assert repr(turn) == "You are a helpful assistant."


def test_turn_repr_assistant_with_tokens():
    """Test that AssistantTurn repr shows content without header/token info."""
    turn = AssistantTurn("The answer is 42.", tokens=(100, 50, 20), cost=0.0025)
    assert repr(turn) == "The answer is 42."


def test_turn_repr_assistant_without_tokens():
    """Test that AssistantTurn repr works without token info."""
    turn = AssistantTurn("Hello!")
    assert repr(turn) == "Hello!"


def test_turn_repr_assistant_no_cached_tokens():
    """Test that AssistantTurn repr shows content without token info."""
    turn = AssistantTurn("Test", tokens=(100, 50, 0), cost=0.001)
    assert repr(turn) == "Test"


def test_chat_repr_header_format():
    """Test Chat repr header shows correct format."""
    chat = ChatOpenAI(api_key="fake_key", system_prompt="Be helpful")
    chat.set_turns(
        [
            UserTurn("Hi"),
            AssistantTurn("Hello!", tokens=(10, 20, 5), cost=0.001),
        ]
    )
    result = repr(chat)

    first_line = result.split("\n")[0]
    assert first_line.startswith("<Chat")
    assert "OpenAI" in first_line
    assert "turns=3" in first_line
    assert "input=10+5" in first_line
    assert "output=20" in first_line
    assert "cost=" in first_line


def test_chat_repr_no_tokens():
    """Test Chat repr when no token info is available."""
    chat = ChatOpenAI(api_key="fake_key")
    chat.set_turns(
        [
            UserTurn("Hi"),
            AssistantTurn("Hello!"),
        ]
    )
    result = repr(chat)

    first_line = result.split("\n")[0]
    assert "turns=2" in first_line
    assert "input=" not in first_line


def test_turn_repr_with_tool_request():
    """Test repr formatting for turns with tool requests."""
    from chatlas import ContentToolRequest

    turn = AssistantTurn(
        [
            ContentToolRequest(id="123", name="get_weather", arguments={"city": "NYC"}),
        ],
        tokens=(50, 30, 0),
    )
    result = repr(turn)

    assert "## Assistant" not in result
    assert "🔧 tool request (123)" in result
    assert 'get_weather(city="NYC")' in result


def test_turn_repr_with_tool_result():
    """Test repr formatting for turns with tool results."""
    request = ContentToolRequest(
        id="123", name="get_weather", arguments={"city": "NYC"}
    )
    turn = UserTurn(
        [
            ContentToolResult(value="72°F and sunny", request=request),
        ]
    )
    result = repr(turn)

    assert "## User" not in result
    assert "✅ tool result (123)" in result
    assert "72°F and sunny" in result


def test_str_unchanged():
    """Verify that __str__ still uses the original emoji-based format."""
    chat = ChatOpenAI(api_key="fake_key")
    chat.set_turns(
        [
            UserTurn("Hi"),
            AssistantTurn("Hello!"),
        ]
    )
    result = str(chat)

    assert "👤" in result or "User" in result
    assert "🤖" in result or "Assistant" in result


def test_json_serialize_with_tool_failure():
    """Test that get_turns() is serializable when a tool call results in failure."""
    # Create a tool request
    request = ContentToolRequest(
        id="test-123",
        name="my_tool",
        arguments={"x": 1},
    )

    # Create a tool result with an error (simulating tool failure)
    error = Exception("Something went wrong")
    result = ContentToolResult(
        value=None,
        error=error,
        request=request,
    )

    # Build turns that include the failed tool result
    chat = ChatOpenAI(api_key="fake_key")
    chat.set_turns(
        [
            UserTurn("Call the tool"),
            AssistantTurn([request]),
            UserTurn([result]),
        ]
    )

    # Verify serialization works
    turns = chat.get_turns()
    turns_json = [x.model_dump_json() for x in turns]

    # Verify we can deserialize them back
    turns_restored = [Turn.model_validate_json(x) for x in turns_json]

    assert len(turns_restored) == 3

    # Check the tool result turn was properly restored
    tool_result_turn = turns_restored[2]
    assert len(tool_result_turn.contents) == 1
    restored_result = tool_result_turn.contents[0]
    assert isinstance(restored_result, ContentToolResult)
    assert restored_result.error is not None
    # After serialization, the Exception becomes a string representation
    assert "Something went wrong" in str(restored_result.error)


@pytest.mark.vcr
def test_partial_turn_preserved_on_close():
    """Closing a streaming generator mid-response preserves the partial turn."""
    chat = ChatOpenAI(model="gpt-5.4")

    gen = chat.stream(
        """
        What are the canonical colors of the ROYGBIV rainbow?
        Put each colour on its own line. Don't use punctuation.
    """
    )
    # Consume a few chunks then close
    chunks = []
    for chunk in gen:
        chunks.append(chunk)
        if len(chunks) >= 3:
            break
    gen.close()

    turns = chat.get_turns()
    assert len(turns) == 2  # user + partial assistant
    assistant_turn = turns[1]
    assert isinstance(assistant_turn, AssistantTurn)
    assert assistant_turn.is_partial
    assert assistant_turn.partial_reason == "interrupted"
    assert len(assistant_turn.text) > 0


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_partial_turn_preserved_on_close_async():
    """Closing an async streaming generator mid-response preserves the partial turn."""
    chat = ChatOpenAI(model="gpt-5.4")

    gen = await chat.stream_async(
        """
        What are the canonical colors of the ROYGBIV rainbow?
        Put each colour on its own line. Don't use punctuation.
    """
    )
    # Consume a few chunks then close
    chunks = []
    async for chunk in gen:
        chunks.append(chunk)
        if len(chunks) >= 3:
            break
    await gen.aclose()

    turns = chat.get_turns()
    assert len(turns) == 2  # user + partial assistant
    assistant_turn = turns[1]
    assert isinstance(assistant_turn, AssistantTurn)
    assert assistant_turn.is_partial
    assert assistant_turn.partial_reason == "interrupted"
    assert len(assistant_turn.text) > 0


def test_partial_turn_display(snapshot):
    chat = ChatOpenAI(model="gpt-5.4")
    chat.set_turns(
        [
            UserTurn("hello"),
            AssistantTurn("response", tokens=(10, 5, 0), cost=0.001),
            UserTurn("more"),
            AssistantTurn("partial response", partial_reason="interrupted"),
        ]
    )
    assert snapshot == repr(chat)


def test_partial_turns_excluded_from_cost():
    chat = ChatOpenAI()
    chat.set_turns(
        [
            UserTurn("hello"),
            AssistantTurn("response", tokens=(10, 5, 0), cost=0.001),
            UserTurn("more"),
            AssistantTurn("partial", partial_reason="interrupted"),
        ]
    )
    # Cost should only include the complete turn
    cost = chat.get_cost()
    assert cost == 0.001

    # get_tokens should skip partial
    tokens = chat.get_tokens()
    assert len(tokens) == 2  # user + assistant from the complete turn only


def test_partial_turns_excluded_from_tokens_mid_conversation():
    """Partial turns in the middle of history (not just trailing) are excluded."""
    chat = ChatOpenAI()
    chat.set_turns(
        [
            UserTurn("hello"),
            AssistantTurn("partial", partial_reason="interrupted"),
            UserTurn("retry"),
            AssistantTurn("response", tokens=(10, 5, 0), cost=0.001),
        ]
    )
    # Cost should only include the complete turn
    cost = chat.get_cost()
    assert cost == 0.001

    # get_tokens should skip the partial pair entirely
    tokens = chat.get_tokens()
    assert len(tokens) == 2  # user + assistant from the complete turn only


def test_content_add():
    from chatlas._content import ContentText, ContentThinking, ContentThinkingDelta

    # ContentText addition
    a = ContentText.model_construct(text="a")
    b = ContentText.model_construct(text="b")
    result = a + b
    assert isinstance(result, ContentText)
    assert result.text == "ab"

    # ContentThinking addition (keeps latest extra)
    t1 = ContentThinking(thinking="a", extra={"k": 1})
    t2 = ContentThinking(thinking="b", extra={"k": 2})
    result = t1 + t2
    assert isinstance(result, ContentThinking)
    assert result.thinking == "ab"
    assert result.extra == {"k": 2}

    # ContentThinkingDelta addition (keeps first phase)
    d1 = ContentThinkingDelta(thinking="x", phase="start")
    d2 = ContentThinkingDelta(thinking="y", phase="body")
    result = d1 + d2
    assert isinstance(result, ContentThinkingDelta)
    assert result.thinking == "xy"
    assert result.phase == "start"

    # Mismatched types return NotImplemented
    assert a.__add__(t1) is NotImplemented


def test_token_count_complete_includes_history_and_system():
    chat = ChatOpenAICompletions(
        model="gpt-4o", system_prompt="You are a terse assistant."
    )
    new_only = chat.token_count("hello there", include="new")

    chat.set_turns(
        [
            UserTurn("a much earlier and quite lengthy question"),
            AssistantTurn("an earlier answer", tokens=(5, 5, 0)),
        ]
    )
    complete = chat.token_count("hello there", include="complete")

    assert new_only > 0
    assert complete > new_only


def test_token_count_normalizes_rich_tool_results_for_provider(monkeypatch):
    history, result = rich_tool_history()
    chat = ChatAnthropic(model="claude-sonnet-4-5", api_key="dummy")
    chat.set_turns(history)
    provider_turns: list[Turn] | None = None

    def token_count_mock(turns: list[Turn], **_kwargs: object) -> int:
        nonlocal provider_turns
        provider_turns = turns
        return 1

    monkeypatch.setattr(chat.provider, "token_count", token_count_mock)

    assert chat.token_count("What does it show?", include="complete") == 1
    assert provider_turns is not None
    assert_rich_tool_result_expanded(provider_turns)
    assert chat.get_turns()[2].contents == [result]


@pytest.mark.asyncio
async def test_token_count_async_normalizes_rich_tool_results_for_provider(
    monkeypatch,
):
    history, result = rich_tool_history()
    chat = ChatAnthropic(model="claude-sonnet-4-5", api_key="dummy")
    chat.set_turns(history)
    provider_turns: list[Turn] | None = None

    async def token_count_async_mock(turns: list[Turn], **_kwargs: object) -> int:
        nonlocal provider_turns
        provider_turns = turns
        return 1

    monkeypatch.setattr(chat.provider, "token_count_async", token_count_async_mock)

    assert await chat.token_count_async("What does it show?", include="complete") == 1
    assert provider_turns is not None
    assert_rich_tool_result_expanded(provider_turns)
    assert chat.get_turns()[2].contents == [result]


def test_token_count_invalid_include_raises():
    chat = ChatOpenAICompletions(model="gpt-4o")

    with pytest.raises(
        ValueError,
        match=re.escape(
            "Expected `include` to be one of 'new' or 'complete', not 'bad_option'"
        ),
    ):
        chat.token_count("hello", include="bad_option")  # type: ignore


def test_truncated_plain_chat_warns():
    # Structured extraction errors on a truncated response; plain chat keeps the
    # partial text but shouldn't hand it back silently (gh-315).
    chat = ChatOpenAI()
    turn = AssistantTurn("partial ans", finish_reason="max_tokens")

    with pytest.warns(UserWarning, match="max_tokens"):
        finalize_assistant_turn(chat.provider, chat.get_model_object(), turn)


def test_complete_plain_chat_does_not_warn():
    chat = ChatOpenAI()
    turn = AssistantTurn("full answer", finish_reason="success")

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        finalize_assistant_turn(chat.provider, chat.get_model_object(), turn)


def test_app_builds_ui_when_chat_already_has_turns(monkeypatch):
    # Regression test: shinychat 0.8 removed the `messages=` parameter from
    # `chat_ui()` (it now raises `TypeError`), but `.app()` used to pass the
    # chat's existing turns through it. That broke `.app()` for any chat with
    # prior turns -- not caught by type checking alone, since the failure is
    # a runtime TypeError from a third-party function.
    import shiny

    chat = ChatOpenAI(model="gpt-5.4")
    chat.set_turns(
        [
            UserTurn("What's 1 + 1?"),
            AssistantTurn("2"),
        ]
    )

    captured_app_ui = None

    class FakeApp:
        def __init__(self, app_ui, server):
            nonlocal captured_app_ui
            captured_app_ui = app_ui

    monkeypatch.setattr(shiny, "App", FakeApp)
    monkeypatch.setattr(shiny, "run_app", lambda *args, **kwargs: None)

    chat.app(launch_browser=False, bg_thread=False)

    assert captured_app_ui is not None
    # This is the call that raised `TypeError` under shinychat 0.8.
    captured_app_ui(None)


def _run_app_server_and_capture_sent_text(chat, monkeypatch, **app_kwargs):
    # Shared plumbing for the `.app()` tests below: capture the real server
    # function chatlas builds (by swapping out `shiny.App`), then drive it
    # through shiny's own browser-free `testserver` and capture every message
    # sent to the (fake) client.
    import shiny
    from shiny._connection import MockConnection
    from shiny.testserver import test_server

    captured_server = None

    class FakeApp:
        def __init__(self, app_ui, server):
            nonlocal captured_server
            captured_server = server

    monkeypatch.setattr(shiny, "App", FakeApp)
    monkeypatch.setattr(shiny, "run_app", lambda *args, **kwargs: None)

    chat.app(launch_browser=False, bg_thread=False, **app_kwargs)
    assert captured_server is not None

    sent_messages: list[str] = []
    original_send = MockConnection.send

    async def capturing_send(self, message):  # noqa: ANN001
        sent_messages.append(message)
        await original_send(self, message)

    monkeypatch.setattr(MockConnection, "send", capturing_send)

    with test_server(captured_server):
        pass

    return sent_messages


def test_app_history_false_replays_existing_turns(monkeypatch):
    # shinychat can't replay pre-existing turns into its conversation-history
    # UI, so `chat.app(history=False)` must append them itself once the
    # session starts.
    chat = ChatOpenAI(model="gpt-5.4")
    chat.set_turns(
        [
            UserTurn("What's 1 + 1?"),
            AssistantTurn("the answer is 4080085"),
        ]
    )

    sent_messages = _run_app_server_and_capture_sent_text(
        chat, monkeypatch, history=False
    )
    assert any("the answer is 4080085" in msg for msg in sent_messages)


def test_app_default_replays_existing_turns(monkeypatch):
    # With `history=` left unset, a chat that already has turns should get
    # the same treatment as `history=False` automatically: shinychat's
    # history feature can't show turns from before the app started, so the
    # default disables it for this chat and replays the turns itself.
    chat = ChatOpenAI(model="gpt-5.4")
    chat.set_turns(
        [
            UserTurn("What's 1 + 1?"),
            AssistantTurn("the answer is 4080085"),
        ]
    )

    sent_messages = _run_app_server_and_capture_sent_text(chat, monkeypatch)
    assert any("the answer is 4080085" in msg for msg in sent_messages)


def test_app_explicit_history_true_overrides_the_auto_disable(monkeypatch):
    # An explicit `history=True` must win over the auto-disable, even though
    # it means these turns won't appear in the UI on load (shinychat itself
    # can't do that with history enabled).
    chat = ChatOpenAI(model="gpt-5.4")
    chat.set_turns(
        [
            UserTurn("What's 1 + 1?"),
            AssistantTurn("the answer is 4080085"),
        ]
    )

    sent_messages = _run_app_server_and_capture_sent_text(
        chat, monkeypatch, history=True
    )
    assert not any("the answer is 4080085" in msg for msg in sent_messages)


def test_get_model_object():
    chat = ChatOpenAI(model="gpt-x")
    assert chat.get_model_object().name == "gpt-x"
    chat.model = "gpt-y"
    assert chat.get_model_object().name == "gpt-y"


def test_set_model_params_lands_on_model():
    chat = ChatOpenAI(model="gpt-x")
    chat.set_model_params(temperature=0.5)
    assert chat.get_model_object().params == {"temperature": 0.5}


def test_kwargs_chat_backed_by_model():
    chat = ChatOpenAI(model="gpt-x", service_tier="flex")
    assert chat.get_model_object().extra_args == {"service_tier": "flex"}
    chat.kwargs_chat = {"temperature": 0.2}
    assert chat.get_model_object().extra_args == {"temperature": 0.2}


def test_fork_has_independent_model():
    chat = ChatOpenAI(model="gpt-x")
    fork = copy.deepcopy(chat)
    fork.model = "gpt-y"
    assert chat.model == "gpt-x"
    assert fork.model == "gpt-y"
    assert chat.get_model_object() is not fork.get_model_object()
