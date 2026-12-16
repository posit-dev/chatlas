import json
import tempfile
from typing import Any

import pytest
from chatlas import (
    AssistantTurn,
    Chat,
    ChatAnthropic,
    ChatGoogle,
    ChatGroq,
    ChatOpenAI,
    ChatVertex,
    ContentToolRequest,
    ContentToolResult,
    UserTurn,
    tool_web_search,
)
from chatlas._batch_chat import (
    BatchJob,
    batch_chat,
    batch_chat_completed,
    batch_chat_structured,
    batch_chat_text,
    structured_result_from_turn,
)
from chatlas._model import Model
from chatlas._provider import BatchStatus
from chatlas._turn import Turn
from chatlas.types import ContentImageInline, ContentJson, ContentText
from pydantic import BaseModel

from .conftest import VCR_MATCH_ON_WITHOUT_BODY, make_vcr_config


# Don't match on body - temp file names are dynamic
@pytest.fixture(scope="module")
def vcr_config():
    return make_vcr_config(match_on=VCR_MATCH_ON_WITHOUT_BODY)


class CountryCapital(BaseModel):
    name: str


def test_can_retrieve_batch(test_batch_dir):
    chat = ChatOpenAI(model="gpt-4o-mini")
    prompts = ["What's the capital of France?", "What's the capital of Germany?"]

    chats = batch_chat(
        chat,
        prompts,
        test_batch_dir / "country-capitals.json",
    )
    assert len(chats) == 2
    assert chats[0] is not None
    assert chats[1] is not None
    turns1 = chats[0].get_turns()
    turns2 = chats[1].get_turns()
    assert len(turns1) == 2
    assert len(turns2) == 2
    assert isinstance(turns1[1], AssistantTurn)
    tokens = turns1[1].tokens or []
    assert len(tokens) == 3

    out = batch_chat_text(
        chat,
        prompts,
        test_batch_dir / "country-capitals.json",
    )
    assert len(out) == 2
    assert out[0] is not None
    assert out[1] is not None
    assert "Paris" in out[0]
    assert "Berlin" in out[1]

    capitals = batch_chat_structured(
        chat,
        prompts,
        test_batch_dir / "country-capitals-structured.json",
        CountryCapital,
    )
    assert len(capitals) == 2
    assert capitals[0] is not None
    assert capitals[1] is not None
    assert capitals[0].name == "Paris"
    assert capitals[1].name == "Berlin"


def test_can_retrieve_google_batch(test_batch_dir):
    """Replays a real, completed Gemini batch job recorded live end-to-end
    (submit -> poll -> retrieve -> parse). This is also a regression test for
    a real crash found during that live run: gemini-3.6-flash attaches a
    non-UTF-8 thought_signature byte blob to every response part, which broke
    JSON-serializing the on-disk batch state (fixed via model_dump(mode="json")
    in GoogleProvider's batch_submit/batch_poll/batch_retrieve)."""
    chat = ChatGoogle(model="gemini-flash-latest")
    prompts = ["What's the capital of France?", "What's the capital of Germany?"]

    chats = batch_chat(
        chat,
        prompts,
        test_batch_dir / "google-capitals.json",
    )
    assert chats is not None
    assert len(chats) == 2
    assert chats[0] is not None
    assert chats[1] is not None
    turns1 = chats[0].get_turns()
    turns2 = chats[1].get_turns()
    assert len(turns1) == 2
    assert len(turns2) == 2
    assert isinstance(turns1[1], AssistantTurn)
    assert turns1[1].tokens is not None

    out = batch_chat_text(
        chat,
        prompts,
        test_batch_dir / "google-capitals.json",
    )
    assert out is not None
    assert len(out) == 2
    assert out[0] is not None
    assert out[1] is not None
    assert "Paris" in out[0]
    assert "Berlin" in out[1]


@pytest.mark.vcr
def test_can_submit_openai_batch():
    with tempfile.NamedTemporaryFile() as temp_file:
        chat = ChatOpenAI()
        prompts = ["What's the capital of France?", "What's the capital of Germany?"]
        job = BatchJob(chat, prompts, temp_file.name, wait=False)
        assert job.stage == "submitting"
        job.step()
        assert job.stage == "waiting"


@pytest.mark.vcr
def test_can_submit_anthropic_batch():
    with tempfile.NamedTemporaryFile() as temp_file:
        chat = ChatAnthropic()
        prompts = ["What's the capital of France?", "What's the capital of Germany?"]
        job = BatchJob(chat, prompts, temp_file.name, wait=False)
        assert job.stage == "submitting"
        job.step()
        assert job.stage == "waiting"


def test_batch_normalizes_rich_tool_results_for_provider():
    request = ContentToolRequest(id="plot-1", name="plot", arguments={})
    image = ContentImageInline(data="aGVsbG8=", image_content_type="image/png")
    result = ContentToolResult(value=image, model_format="as_is", request=request)
    chat = ChatAnthropic(model="claude-sonnet-4-5", api_key="dummy")
    chat.set_turns(
        [
            UserTurn("plot the data"),
            AssistantTurn([request]),
            UserTurn([result]),
            AssistantTurn("The chart is ready."),
        ]
    )
    provider_conversations: list[list[Turn]] | None = None

    def batch_submit_mock(
        conversations: list[list[Turn]],
        data_model: type[BaseModel] | None = None,
        tools: dict[str, Any] | None = None,
        *,
        model: Model,
    ) -> dict[str, str]:
        nonlocal provider_conversations
        provider_conversations = conversations
        return {"id": "123"}

    with tempfile.NamedTemporaryFile() as temp_file:
        job = BatchJob(chat, ["What does it show?"], temp_file.name, wait=False)
        job.provider.batch_submit = batch_submit_mock
        job.step()

    assert provider_conversations is not None
    provider_result_turn = provider_conversations[0][2]
    assert isinstance(provider_result_turn, UserTurn)
    assert any(isinstance(x, ContentImageInline) for x in provider_result_turn.contents)
    assert chat.get_turns()[2].contents == [result]


def test_builtin_tools_are_passed_to_batch_submit():
    chat = ChatOpenAI(model="gpt-4o-mini", api_key="dummy")
    chat.register_tool(tool_web_search())

    submitted_tools: dict[str, Any] | None = None

    def batch_submit_mock(
        conversations: list[list[Turn]],
        data_model: type[BaseModel] | None = None,
        tools: dict[str, Any] | None = None,
        *,
        model: Model,
    ) -> dict[str, str]:
        nonlocal submitted_tools
        submitted_tools = tools
        return {"id": "123"}

    with tempfile.NamedTemporaryFile() as temp_file:
        job = BatchJob(chat, ["What's your name?"], temp_file.name, wait=False)
        job.provider.batch_submit = batch_submit_mock
        job.step()

    assert submitted_tools is not None
    assert list(submitted_tools.values()) == chat.get_tools()


def test_errors_if_chat_has_non_builtin_tools():
    def one() -> int:
        """Returns one."""
        return 1

    chat = ChatOpenAI(model="gpt-4o-mini", api_key="dummy")
    chat.register_tool(one)

    with tempfile.NamedTemporaryFile() as temp_file:
        with pytest.raises(ValueError, match="built-in tools"):
            BatchJob(chat, ["a"], temp_file.name, wait=False)


def test_tools_hash_detects_changed_builtin_tool_options():
    """A `ToolWebSearch`/`ToolWebFetch` always reports the same placeholder
    `.definition` (the real, provider-specific definition is computed lazily
    by `.get_definition()`), so the state hash must cover each tool's actual
    configuration, not just its definition, or a changed option would go
    undetected and silently reuse a stale batch."""

    def make_chat(**tool_kwargs: Any) -> Chat:
        chat = ChatOpenAI(model="gpt-4o-mini", api_key="dummy")
        chat.register_tool(tool_web_search(**tool_kwargs))
        chat.provider.batch_submit = lambda *args, **kwargs: {"id": "123"}
        return chat

    with tempfile.NamedTemporaryFile() as temp_file:
        job = BatchJob(
            make_chat(allowed_domains=["nytimes.com"]),
            ["hi"],
            temp_file.name,
            wait=False,
        )
        job.step()

        with pytest.raises(ValueError, match="tools doesn't match stored value"):
            BatchJob(
                make_chat(allowed_domains=["bbc.com"]),
                ["hi"],
                temp_file.name,
                wait=False,
            )


def test_legacy_state_file_without_tools_hash_loads_successfully():
    """State files written before built-in tools were hashed have no "tools"
    key. They must keep loading (as an empty-tools submission) instead of
    failing validation and stranding in-flight jobs after an upgrade."""
    with tempfile.NamedTemporaryFile(suffix=".json") as temp_file:
        chat = ChatOpenAIMockBatchSubmit()
        job = BatchJob(chat, ["What's your name?"], temp_file.name)
        job.step()

        with open(temp_file.name) as f:
            state = json.load(f)
        del state["hash"]["tools"]
        with open(temp_file.name, "w") as f:
            json.dump(state, f)

        reloaded = BatchJob(chat, ["What's your name?"], temp_file.name, wait=False)
        assert reloaded.stage == "waiting"


def test_groq_batch_support_via_inheritance():
    """ChatGroq() gets full OpenAI-shaped batch support purely via inheritance.

    Groq's real batch API (verified against ellmer's provider-groq.R) is the
    OpenAI Batches API shape, verbatim -- so no Groq-specific batch code is
    needed. This guards against something later overriding that inheritance.
    """
    from chatlas._provider_openai_generic import OpenAIAbstractProvider

    chat = ChatGroq(api_key="dummy")
    provider_cls = type(chat.provider)
    assert chat.provider.has_batch_support()
    assert provider_cls.batch_submit is OpenAIAbstractProvider.batch_submit
    assert provider_cls.batch_poll is OpenAIAbstractProvider.batch_poll
    assert provider_cls.batch_status is OpenAIAbstractProvider.batch_status
    assert provider_cls.batch_retrieve is OpenAIAbstractProvider.batch_retrieve


@pytest.mark.vcr
def test_can_submit_google_batch():
    with tempfile.NamedTemporaryFile() as temp_file:
        chat = ChatGoogle(model="gemini-3.5-flash")
        prompts = ["What's the capital of France?", "What's the capital of Germany?"]
        job = BatchJob(chat, prompts, temp_file.name, wait=False)
        assert job.stage == "submitting"
        job.step()
        assert job.stage == "waiting"


def test_informative_errors(test_batch_dir):
    with pytest.raises(ValueError, match="not supported by this provider"):
        batch_chat(
            ChatVertex(),
            [],
            "foo.json",
        )

    with pytest.raises(ValueError, match="provider doesn't match stored value"):
        batch_chat(
            ChatAnthropic(),
            [],
            test_batch_dir / "country-capitals.json",
        )

    with pytest.raises(ValueError, match="model doesn't match stored value"):
        batch_chat(
            ChatOpenAI(model="gpt-5"),
            [],
            test_batch_dir / "country-capitals.json",
        )

    with pytest.raises(ValueError, match="prompts doesn't match stored value"):
        batch_chat(
            ChatOpenAI(model="gpt-4o-mini"),
            ["foo"],
            test_batch_dir / "country-capitals.json",
        )

    with pytest.raises(ValueError, match="user_turns doesn't match stored value"):
        batch_chat(
            ChatOpenAI(model="gpt-4o-mini", system_prompt="foo"),
            [
                "What's the capital of France?",
                "What's the capital of Germany?",
            ],
            test_batch_dir / "country-capitals.json",
        )


def ChatOpenAIMockBatchSubmit(*, working: bool = False, **kwargs):
    chat = ChatOpenAI(**kwargs)

    def batch_submit_mock(*args, **kwargs):
        return {"id": "123"}

    def batch_poll_mock(*args, **kwargs):
        return {"id": "123", "results": True}

    def batch_status_mock(*args, **kwargs):
        return BatchStatus(
            working=working,
            n_processing=0,
            n_failed=0,
            n_succeeded=1,
        )

    def batch_retrieve_mock(*args, **kwargs):
        return [{"x": 1, "y": 2}]

    chat.provider.batch_submit = batch_submit_mock
    chat.provider.batch_poll = batch_poll_mock
    chat.provider.batch_status = batch_status_mock
    chat.provider.batch_retrieve = batch_retrieve_mock

    return chat


def test_steps_in_logical_order():
    with tempfile.NamedTemporaryFile() as temp_file:
        chat = ChatOpenAIMockBatchSubmit()
        prompts = ["What's your name?"]
        job = BatchJob(chat, prompts, temp_file.name)

        def completed():
            return batch_chat_completed(chat, prompts, temp_file.name)

        assert job.stage == "submitting"
        assert not completed()

        job.step()
        assert job.stage == "waiting"
        job._load_state()
        assert job.stage == "waiting"
        assert job.batch == {"id": "123"}
        assert completed()

        job.step()
        assert job.stage == "retrieving"
        job._load_state()
        assert job.stage == "retrieving"
        assert job.batch == {"id": "123", "results": True}
        assert completed()

        job.step()
        assert job.stage == "done"
        job._load_state()
        assert job.stage == "done"
        assert job.results == [{"x": 1, "y": 2}]
        assert completed()


def test_run_all_steps_at_once():
    with tempfile.NamedTemporaryFile() as temp_file:
        chat = ChatOpenAIMockBatchSubmit()
        prompts = ["What's your name?"]
        job = BatchJob(chat, prompts, temp_file.name)

        job = job.step_until_done()
        assert job is not None
        assert job.stage == "done"
        assert job.results == [{"x": 1, "y": 2}]


def test_can_avoid_blocking():
    with tempfile.NamedTemporaryFile() as temp_file:
        chat = ChatOpenAIMockBatchSubmit(working=True)
        job = BatchJob(
            chat,
            ["What's your name?"],
            temp_file.name,
            wait=False,
        )

        assert job.step_until_done() is None


def test_batch_chat_returns_none_when_incomplete():
    with tempfile.NamedTemporaryFile(suffix=".json") as temp_file:
        chat = ChatOpenAIMockBatchSubmit(working=True)
        prompts = ["What's your name?"]

        result = batch_chat(chat, prompts, temp_file.name, wait=False)
        assert result is None

        result_text = batch_chat_text(chat, prompts, temp_file.name, wait=False)
        assert result_text is None

        result_structured = batch_chat_structured(
            chat, prompts, temp_file.name, CountryCapital, wait=False
        )
        assert result_structured is None


class Person(BaseModel):
    name: str
    age: int


def test_structured_result_from_turn_passes_through_missing_turn():
    """A turn that's None (request failed, or never performed) stays None,
    matching how `batch_chat_structured()` already represents that case."""
    assert structured_result_from_turn(None, Person, index=0) is None


def test_structured_result_from_turn_extracts_valid_data():
    turn = AssistantTurn(
        [ContentJson(value={"name": "Alex", "age": 42})],
        finish_reason="success",
    )

    result = structured_result_from_turn(turn, Person, index=0)

    assert result == Person(name="Alex", age=42)


def test_structured_result_from_turn_records_missing_json_as_none(recwarn):
    """A response with no JSON content (e.g. a prose refusal) doesn't crash
    the whole batch; it's recorded as None for that one prompt, with a
    warning explaining why."""
    turn = AssistantTurn(
        [ContentText(text="I'm sorry, I can't do that.")],
        finish_reason="success",
    )

    result = structured_result_from_turn(turn, Person, index=2)

    assert result is None
    assert any("Data extraction failed" in str(w.message) for w in recwarn.list)
    assert any("prompt 2" in str(w.message) for w in recwarn.list)


def test_structured_result_from_turn_records_schema_mismatch_as_none(recwarn):
    turn = AssistantTurn(
        [ContentJson(value={"name": "Alex"})],  # missing required `age`
        finish_reason="success",
    )

    result = structured_result_from_turn(turn, Person, index=0)

    assert result is None
    assert len(recwarn.list) == 1


def test_structured_result_from_turn_prefers_finish_reason_over_parse_error(recwarn):
    """A finish reason explaining the truncation is more useful than a
    generic parse error, so it takes precedence."""
    turn = AssistantTurn(
        [ContentJson(value={"name": "Alex", "age": 42})],
        finish_reason="max_tokens",
    )

    result = structured_result_from_turn(turn, Person, index=0)

    assert result is None
    assert any("max_tokens" in str(w.message) for w in recwarn.list)


def test_structured_result_from_turn_leaves_healthy_finish_reasons_alone():
    for finish_reason in ["success", "tool_use", "stop_sequence", None]:
        turn = AssistantTurn(
            [ContentJson(value={"name": "Alex", "age": 42})],
            finish_reason=finish_reason,
        )

        result = structured_result_from_turn(turn, Person, index=0)

        assert result == Person(name="Alex", age=42)


def test_result_turns_recovers_from_a_bad_result():
    """A result that can't be converted into a turn (e.g. because the
    response is truncated and the provider refuses to parse it) doesn't
    prevent every other result in the batch from being retrieved."""
    with tempfile.NamedTemporaryFile(suffix=".json") as temp_file:
        chat = ChatOpenAIMockBatchSubmit()
        job = BatchJob(chat, ["a", "b"], temp_file.name, data_model=Person, wait=False)
        job.results = [{"bad": True}, {"x": 1}]

        def flaky_batch_result_turn(result, has_data_model=False):
            if result.get("bad"):
                raise ValueError("boom")
            return AssistantTurn(
                [ContentJson(value={"name": "Alex", "age": 42})],
                finish_reason="success",
            )

        chat.provider.batch_result_turn = flaky_batch_result_turn

        with pytest.warns(UserWarning, match="boom"):
            turns = job.result_turns()

        assert turns[0] is None
        assert isinstance(turns[1], AssistantTurn)
