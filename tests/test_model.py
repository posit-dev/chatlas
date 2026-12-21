import copy
import warnings

import chatlas
import pytest
from chatlas import Chat, ChatAnthropic, ChatOpenAI, Provider
from chatlas.types import Model, StructuredOutputMode
from pydantic import BaseModel


def test_model_defaults():
    m = Model(name="gpt-x")
    assert m.name == "gpt-x"
    assert m.params == {}
    assert m.extra_args == {}


def test_model_defaults_not_shared():
    a = Model(name="a")
    b = Model(name="b")
    assert a.params is not b.params
    assert a.extra_args is not b.extra_args


class OldStyleProvider(Provider):
    """A custom provider written against the pre-`Model` API."""

    def __init__(self, model: str | None = "m"):
        super().__init__(name="old", model=model)

    def list_models(self):
        return []

    def chat_perform(self, *, model, stream, turns, tools, data_model, kwargs): ...

    async def chat_perform_async(
        self, *, model, stream, turns, tools, data_model, kwargs
    ): ...

    def stream_content(self, chunk, completion, turns=()):
        return []

    def stream_merge_chunks(self, completion, chunk):
        return completion

    def stream_turn(self, completion, has_data_model, turns=()): ...

    def value_turn(self, completion, has_data_model, turns=()): ...

    def value_tokens(self, completion):
        return None

    def token_count(self, turns, *, model, tools, data_model):
        return 0

    async def token_count_async(self, turns, *, model, tools, data_model):
        return 0

    def translate_model_params(self, params):
        return {}

    def supported_model_params(self):
        return set()


def test_provider_model_getter_deprecated():
    chat = ChatOpenAI(model="gpt-x")
    with pytest.warns(DeprecationWarning, match="Provider.model"):
        assert chat.provider.model == "gpt-x"


def test_old_style_provider_still_works():
    with pytest.warns(DeprecationWarning, match=r"Provider\(model=\)") as record:
        provider = OldStyleProvider()
    assert len(record) == 1
    chat = Chat(provider)
    assert chat.model == "m"


def test_provider_model_setter_reaches_chat():
    chat = ChatOpenAI(model="gpt-x")
    with pytest.warns(DeprecationWarning, match="Provider.model"):
        chat.provider.model = "gpt-y"
    assert chat.model == "gpt-y"


def test_chat_requires_model():
    provider = OldStyleProvider(model=None)
    with pytest.raises(ValueError, match="`model` is required"):
        Chat(provider)


def test_builtin_constructors_dont_warn():
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        assert ChatOpenAI(model="gpt-x").get_model_object().name == "gpt-x"
        assert ChatAnthropic(model="claude-x").get_model_object().name == "claude-x"


def test_second_chat_on_provider_doesnt_share_settings():
    c1 = ChatOpenAI(model="gpt-x")
    c2 = Chat(c1.provider)
    c2.set_model_params(temperature=0)
    c2.kwargs_chat = {"service_tier": "flex"}
    assert c2.model == "gpt-x"
    assert c1.get_model_object().params == {}
    assert c1.kwargs_chat == {}


def test_chat_doesnt_mutate_passed_model():
    provider = ChatOpenAI(model="gpt-x").provider
    m = Model(name="gpt-x")
    chat = Chat(provider, kwargs_chat={"service_tier": "flex"}, model=m)
    chat.set_model_params(temperature=0)
    assert m == Model(name="gpt-x")


def test_get_model_object_returns_a_copy():
    chat = ChatOpenAI(model="gpt-x")
    chat.get_model_object().name = "gpt-y"
    chat.get_model_object().params["temperature"] = 0
    assert chat.model == "gpt-x"
    assert chat.get_model_object().params == {}


def test_failed_provider_swap_keeps_old_model():
    chat = ChatOpenAI(model="gpt-x")

    def fail(value):
        raise ImportError("missing SDK")

    chat.provider.set_model = fail  # pyright: ignore[reportAttributeAccessIssue]
    with pytest.raises(ImportError):
        chat.model = "gpt-y"
    assert chat.model == "gpt-x"


class Uncopyable:
    """Stands in for a live MCP ClientSession, which can't be deep-copied."""

    def __deepcopy__(self, memo):
        raise TypeError("cannot pickle '_asyncio.Task' object")


def test_model_with_uncopyable_extra_args():
    provider = ChatOpenAI(model="gpt-x").provider
    session = Uncopyable()
    chat = Chat(provider, model=Model(name="gpt-x", extra_args={"tools": [session]}))
    assert chat.get_model_object().extra_args["tools"] == [session]
    assert copy.deepcopy(chat).kwargs_chat["tools"] == [session]


def test_model_copies_dont_share_stop_sequences():
    provider = ChatOpenAI(model="gpt-x").provider
    chat = Chat(provider, model=Model(name="gpt-x", params={"stop_sequences": ["a"]}))
    chat.get_model_object().params["stop_sequences"].append("b")
    fork = copy.deepcopy(chat)
    fork._model.params["stop_sequences"].append("c")
    assert chat.get_model_object().params["stop_sequences"] == ["a"]


def test_structured_output_mode_defaults_to_auto():
    assert Model(name="claude-x").structured_output_mode == "auto"


def test_structured_output_mode_is_a_model_setting():
    chat = ChatAnthropic(model="claude-sonnet-4-5", structured_output_mode="tool")
    assert chat.get_model_object().structured_output_mode == "tool"
    chat.model = "claude-opus-4-5"
    assert chat.get_model_object().structured_output_mode == "tool"
    assert copy.deepcopy(chat).get_model_object().structured_output_mode == "tool"


def test_structured_output_mode_decides_the_request():
    class Person(BaseModel):
        name: str

    provider = ChatAnthropic(model="claude-sonnet-4-5").provider

    def request(mode: StructuredOutputMode):
        model = Model(name="claude-sonnet-4-5", structured_output_mode=mode)
        return provider._chat_perform_args(  # pyright: ignore[reportAttributeAccessIssue]
            stream=False, turns=[], tools={}, data_model=Person, model=model
        )

    assert "output_config" in request("native")
    assert request("tool")["tool_choice"]["name"] == "_structured_tool_call"


def chat_bedrock(model: Model) -> Chat:
    return chatlas.ChatBedrock(model=model, aws_region="us-east-1")


def chat_bedrock_anthropic(model: Model) -> Chat:
    return chatlas.ChatBedrockAnthropic(
        model=model, aws_region="us-east-1", aws_access_key="a", aws_secret_key="s"
    )


def chat_posit(model: Model) -> Chat:
    return chatlas.ChatPosit(model=model, credentials=lambda: "token")


def chat_vertex(model: Model) -> Chat:
    return chatlas.ChatVertex(model=model, project="p", location="us")


@pytest.mark.parametrize(
    "constructor",
    [
        chatlas.ChatAnthropic,
        chat_bedrock,
        chat_bedrock_anthropic,
        chatlas.ChatCloudflare,
        chatlas.ChatDeepSeek,
        chatlas.ChatGoogle,
        chatlas.ChatGroq,
        chatlas.ChatHuggingFace,
        chatlas.ChatMistral,
        chatlas.ChatOpenAI,
        chatlas.ChatOpenAICompletions,
        chatlas.ChatOpenRouter,
        chatlas.ChatPerplexity,
        chatlas.ChatPortkey,
        chat_posit,
        chat_vertex,
    ],
)
def test_constructors_accept_a_model(constructor, monkeypatch):
    for var in ("PERPLEXITY_API_KEY", "PORTKEY_API_KEY"):
        monkeypatch.setenv(var, "dummy")

    model = Model(
        name="some-model", params={"temperature": 0}, structured_output_mode="tool"
    )
    got = constructor(model=model).get_model_object()
    assert got.name == "some-model"
    assert got.params == {"temperature": 0}
    assert got.structured_output_mode == "tool"
    assert model == Model(
        name="some-model", params={"temperature": 0}, structured_output_mode="tool"
    )


def test_constructor_argument_overrides_the_models_mode():
    model = Model(name="claude-sonnet-4-5", structured_output_mode="tool")
    chat = ChatAnthropic(model=model, structured_output_mode="native")
    assert chat.get_model_object().structured_output_mode == "native"
    assert model.structured_output_mode == "tool"


def test_bedrock_strips_region_prefix_from_a_models_name():
    model = Model(name="us.anthropic.claude-haiku-4-5", params={"temperature": 0})
    chat = chatlas.ChatBedrock(model=model, api="messages", aws_region="us-east-1")
    assert chat.get_model_object() == Model(
        name="anthropic.claude-haiku-4-5", params={"temperature": 0}
    )
