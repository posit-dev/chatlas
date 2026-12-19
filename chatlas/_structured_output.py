"""
How a provider with both native structured output and the private extraction
tool picks between them: native first, falling back when the provider says
native output can't handle the model or the schema.
"""

from __future__ import annotations

import re
from typing import Any, Callable, Literal, Optional

import orjson
from pydantic import BaseModel

from ._model import Model

# Each rung is tried only after the provider rejects the one above it:
# native output, then the extraction tool forced via `tool_choice`, then the
# extraction tool offered without forcing (for models that reject a forced
# tool choice, such as Claude Sonnet/Opus 5.5).
Rung = Literal["native", "forced_tool", "unforced_tool"]

NATIVE_UNSUPPORTED_FOR_MODEL = (
    # Bedrock Converse
    "doesn't support the outputConfig field",
    # Bedrock's Messages API (e.g. Claude Haiku 4.5)
    "output_config.format: Extra inputs are not permitted",
)
NATIVE_UNSUPPORTED_FOR_SCHEMA = (
    "output_config.format.schema",
    "too many optional parameters",
    "too many parameters with union types",
    "Schema is too complex",
)
# Models that accept native output but don't honor it (gpt-oss on Bedrock
# writes prose before the JSON), so "auto" starts them at the tool call.
IGNORES_NATIVE_OUTPUT = ("gpt-oss",)

FORCED_TOOL_UNSUPPORTED_FOR_MODEL = (
    'tool_choice: type "tool" and "any" are not supported',
)


def supports_structured_outputs(model_name: str) -> bool:
    """
    Check if the model supports the structured outputs API.

    https://platform.claude.com/docs/en/build-with-claude/structured-outputs

    The pattern isn't anchored to the start, so Bedrock IDs (`anthropic.claude-...`,
    or with a cross-region prefix such as `us.anthropic.claude-...`) match too.
    """
    return bool(re.search(r"claude-[a-z]+-(4-[5-9]|[5-9]|[1-9]\d)(-|$)", model_name))


class StructuredOutputLadder:
    """
    Picks the rung for a request from the model's `structured_output_mode`,
    and remembers the rejections that moved a (model, schema) down, so each
    failed rung is paid for once.
    """

    def __init__(self, starts_native: Callable[[str], bool] | None = None):
        """
        `starts_native` says whether `"auto"` tries native output first for a
        model name; by default, every model except older Claude and models in
        `IGNORES_NATIVE_OUTPUT`.
        """
        self._starts_native = starts_native or starts_native_by_default
        self._native_unsupported: set[str] = set()
        self._forced_unsupported: set[str] = set()
        self._rejected_schemas: set[tuple[str, type[BaseModel]]] = set()

    def rung(
        self, model: Model, data_model: Optional[type[BaseModel]]
    ) -> Optional[Rung]:
        """The rung for a request, or None if it has no `data_model`."""
        if data_model is None:
            return None
        mode = model.structured_output_mode
        if mode == "native":
            return "native"
        if mode == "auto" and not (
            not self._starts_native(model.name)
            or model.name in self._native_unsupported
            or (model.name, data_model) in self._rejected_schemas
        ):
            return "native"
        if model.name in self._forced_unsupported:
            return "unforced_tool"
        return "forced_tool"

    def fall_back(
        self,
        rung: Optional[Rung],
        model: Model,
        data_model: Optional[type[BaseModel]],
        error_message: str,
    ) -> bool:
        """
        Record `error_message`, the provider's rejection of a request sent on
        `rung`. Returns whether it moved the request to a lower rung, i.e.
        whether to retry.
        """
        if rung is None or data_model is None:
            return False
        if rung == "native" and model.structured_output_mode == "auto":
            if mentions(error_message, NATIVE_UNSUPPORTED_FOR_MODEL):
                self._native_unsupported.add(model.name)
                return True
            if mentions(error_message, NATIVE_UNSUPPORTED_FOR_SCHEMA):
                self._rejected_schemas.add((model.name, data_model))
                return True
        if rung == "forced_tool" and mentions(
            error_message, FORCED_TOOL_UNSUPPORTED_FOR_MODEL
        ):
            self._forced_unsupported.add(model.name)
            return True
        return False


def fallback_instruction(tool_name: str) -> str:
    # Without this, Claude 5.5 often answers a conversational prompt in prose
    # instead of calling an unforced extraction tool.
    return f"Respond by calling the `{tool_name}` tool."


def parse_structured_text(text: str) -> Any:
    try:
        return orjson.loads(text)
    except orjson.JSONDecodeError:
        raise ValueError(
            f"The model didn't return structured data. It replied: {text[:200]!r}"
        ) from None


def starts_native_by_default(model_name: str) -> bool:
    if "claude" in model_name:
        return supports_structured_outputs(model_name)
    return not mentions(model_name, IGNORES_NATIVE_OUTPUT)


def mentions(message: str, needles: tuple[str, ...]) -> bool:
    return any(needle in message for needle in needles)
