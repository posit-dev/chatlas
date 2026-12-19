import pytest
from chatlas._structured_output import (
    StructuredOutputLadder,
    fallback_instruction,
    parse_structured_text,
    supports_structured_outputs,
)
from chatlas.types import Model, StructuredOutputMode
from pydantic import BaseModel

CIRCULAR = (
    "output_config.format.schema: Invalid schema: Circular reference detected "
    "in schema definitions: Section -> Section."
)
TOO_COMPLEX = "The model returned the following errors: compilation exceeded limits: Schema is too complex."
NO_OUTPUT_CONFIG = (
    "This model doesn't support the outputConfig field. "
    "Remove outputConfig and try again."
)
NO_FORCED_TOOL = 'tool_choice: type "tool" and "any" are not supported for this model.'


class Person(BaseModel):
    name: str


class Section(BaseModel):
    title: str
    subsections: list["Section"] = []


def model(name: str, mode: StructuredOutputMode = "auto") -> Model:
    return Model(name=name, structured_output_mode=mode)


SONNET = model("claude-sonnet-5-5")


def test_no_rung_without_a_data_model():
    ladder = StructuredOutputLadder()
    assert ladder.rung(SONNET, None) is None
    assert not ladder.fall_back(None, SONNET, None, CIRCULAR)


@pytest.mark.parametrize(
    "name", ["claude-sonnet-5-5", "us.openai.gpt-5-5", "moonshotai.kimi-k3"]
)
def test_auto_starts_native(name):
    assert StructuredOutputLadder().rung(model(name), Person) == "native"


@pytest.mark.parametrize(
    "name", ["claude-sonnet-4", "us.anthropic.claude-3-5-haiku-20241022-v1:0"]
)
def test_auto_older_claude_starts_forced(name):
    assert StructuredOutputLadder().rung(model(name), Person) == "forced_tool"


def test_native_and_tool_modes():
    ladder = StructuredOutputLadder()
    assert ladder.rung(model("claude-sonnet-4", "native"), Person) == "native"
    assert ladder.rung(model("claude-sonnet-5-5", "tool"), Person) == "forced_tool"


def test_schema_rejection_is_per_schema():
    ladder = StructuredOutputLadder()
    assert ladder.fall_back("native", SONNET, Section, CIRCULAR)
    assert ladder.rung(SONNET, Section) == "forced_tool"
    assert ladder.rung(SONNET, Person) == "native"
    assert ladder.rung(model("claude-opus-5-5"), Section) == "native"


def test_slow_schema_rejection_is_per_schema():
    ladder = StructuredOutputLadder()
    sonnet = model("us.anthropic.claude-sonnet-4-6")
    assert ladder.fall_back("native", sonnet, Person, TOO_COMPLEX)
    assert ladder.rung(sonnet, Person) == "forced_tool"
    assert ladder.rung(sonnet, Section) == "native"


def test_unsupported_output_config_is_per_model():
    ladder = StructuredOutputLadder()
    llama = model("us.meta.llama4")
    assert ladder.fall_back("native", llama, Person, NO_OUTPUT_CONFIG)
    assert ladder.rung(llama, Section) == "forced_tool"


def test_forced_rejection_moves_to_unforced():
    ladder = StructuredOutputLadder()
    assert ladder.fall_back("native", SONNET, Section, CIRCULAR)
    assert ladder.fall_back("forced_tool", SONNET, Section, NO_FORCED_TOOL)
    assert ladder.rung(SONNET, Section) == "unforced_tool"

    class Tree(BaseModel):
        children: list["Tree"] = []

    assert ladder.fall_back("native", SONNET, Tree, CIRCULAR)
    assert ladder.rung(SONNET, Tree) == "unforced_tool"


def test_unrelated_error_does_not_fall_back():
    ladder = StructuredOutputLadder()
    assert not ladder.fall_back(
        "native", SONNET, Person, "max_tokens: must be greater than 0"
    )
    assert ladder.rung(SONNET, Person) == "native"


def test_native_mode_never_falls_back():
    ladder = StructuredOutputLadder()
    sonnet = model("claude-sonnet-5-5", "native")
    assert not ladder.fall_back("native", sonnet, Section, CIRCULAR)
    assert ladder.rung(sonnet, Section) == "native"


def test_tool_mode_still_reaches_unforced():
    ladder = StructuredOutputLadder()
    sonnet = model("claude-sonnet-5-5", "tool")
    assert ladder.fall_back("forced_tool", sonnet, Person, NO_FORCED_TOOL)
    assert ladder.rung(sonnet, Person) == "unforced_tool"


def test_a_models_mode_doesnt_change_what_was_learned():
    # Chats that share a provider can each set their own mode.
    ladder = StructuredOutputLadder()
    assert ladder.fall_back("native", SONNET, Section, CIRCULAR)
    assert ladder.rung(model("claude-sonnet-5-5", "native"), Section) == "native"
    assert ladder.rung(SONNET, Section) == "forced_tool"


def test_message_for_other_rung_is_ignored():
    ladder = StructuredOutputLadder()
    assert not ladder.fall_back("native", SONNET, Person, NO_FORCED_TOOL)
    assert not ladder.fall_back("unforced_tool", SONNET, Person, CIRCULAR)
    assert ladder.rung(SONNET, Person) == "native"


def test_parse_structured_text():
    assert parse_structured_text('{"a": 1}') == {"a": 1}
    with pytest.raises(ValueError, match="didn't return structured data") as e:
        parse_structured_text("Glad to hear it's nice out!")
    assert "Glad to hear" in str(e.value)


def test_fallback_instruction_names_the_tool():
    assert "`structured_tool_call__`" in fallback_instruction("structured_tool_call__")


@pytest.mark.parametrize("name", ["openai.gpt-oss-20b-1:0", "openai.gpt-oss-120b-1:0"])
def test_auto_skips_native_for_models_that_ignore_it(name):
    # gpt-oss accepts native output on Bedrock but writes prose before the JSON.
    ladder = StructuredOutputLadder()
    assert ladder.rung(model(name), Person) == "forced_tool"
    assert ladder.rung(model(name, "native"), Person) == "native"


@pytest.mark.parametrize(
    "name",
    ["deepseek-chat", "arn:aws:bedrock:us-east-1:1:application-inference-profile/x"],
)
def test_claude_only_ladder_starts_other_names_at_tool(name):
    ladder = StructuredOutputLadder(starts_native=supports_structured_outputs)
    assert ladder.rung(model(name), Person) == "forced_tool"
    assert ladder.rung(SONNET, Person) == "native"


def test_messages_api_output_config_rejection_is_per_model():
    # Bedrock's Messages API rejects native output this way for e.g. Haiku 4.5.
    ladder = StructuredOutputLadder()
    haiku = model("claude-haiku-4-5")
    message = "output_config.format: Extra inputs are not permitted"
    assert ladder.fall_back("native", haiku, Person, message)
    assert ladder.rung(haiku, Section) == "forced_tool"
