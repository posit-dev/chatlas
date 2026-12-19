from __future__ import annotations

import copy
from dataclasses import dataclass, field, replace
from typing import Any, Literal

from ._logging import log_model_default
from ._typing_extensions import TypedDict


class StandardModelParams(TypedDict, total=False):
    """
    A TypedDict representing the standard model parameters that can be set
    when using a [](`~chatlas.Chat`) instance.
    """

    temperature: float
    top_p: float
    top_k: int
    frequency_penalty: float
    presence_penalty: float
    seed: int
    max_tokens: int
    log_probs: bool
    stop_sequences: list[str]


StandardModelParamNames = Literal[
    "temperature",
    "top_p",
    "top_k",
    "frequency_penalty",
    "presence_penalty",
    "seed",
    "max_tokens",
    "log_probs",
    "stop_sequences",
]

StructuredOutputMode = Literal["auto", "native", "tool"]


@dataclass
class Model:
    """
    A model configuration.

    A `Model` captures the details of a specific model: its name, standard
    parameters, and any extra arguments to include in the API request body.
    It's paired with a [](`~chatlas.Provider`), which captures *who* you're
    talking to, while the `Model` captures *what* you're asking for.

    You generally don't need to create `Model` objects directly: `Chat*()`
    functions like [](`~chatlas.ChatOpenAI`) and [](`~chatlas.ChatAnthropic`)
    create one from the model name you give them. To choose a model's other
    settings up front, pass a `Model` wherever those functions accept a model
    name. Use [](`~chatlas.Chat.get_model_object`) to get the one a chat is
    using.

    Parameters
    ----------
    name
        Name of the model (e.g. `"gpt-4.1"`, `"claude-sonnet-4-6"`).
    params
        Standard model parameters, as set by
        [](`~chatlas.Chat.set_model_params`).
    extra_args
        Extra arguments to include in every request body (the same as
        `Chat(kwargs_chat=)`).
    structured_output_mode
        How to extract structured data (`data_model=`) from a model that
        offers more than one way: Claude models, and any model on
        [](`~chatlas.ChatBedrock`). `"auto"` (the default) uses the model's
        native structured output, which streams, and falls back to a tool call
        when the model or the schema isn't supported (e.g., a recursive model
        with Claude). `"native"` uses only native structured output; `"tool"`
        uses only the tool call, which doesn't stream. Models with a single
        way ignore this.

    Examples
    --------
    ```python
    from chatlas.types import Model

    Model(name="gpt-4.1")
    Model(name="claude-sonnet-4-6", params={"temperature": 0})
    ```

    ```python
    from chatlas import ChatAnthropic

    chat = ChatAnthropic(
        model=Model(name="claude-sonnet-4-6", params={"temperature": 0})
    )
    ```
    """

    name: str
    params: StandardModelParams = field(default_factory=StandardModelParams)
    extra_args: dict[str, Any] = field(default_factory=dict)
    structured_output_mode: StructuredOutputMode = "auto"


def as_model(model: str | Model | None, default: str) -> Model:
    """The `Model` for a `Chat*()` function's `model` argument."""
    if isinstance(model, Model):
        return model
    return Model(name=log_model_default(default) if model is None else model)


def copy_model(model: Model) -> Model:
    # `extra_args` is copied shallowly: it may hold live handles (e.g., an MCP
    # ClientSession in Google's `config.tools`) that can't be deep-copied.
    return replace(
        model,
        params=copy.deepcopy(model.params),
        extra_args=model.extra_args.copy(),
    )
