from __future__ import annotations

import copy
from dataclasses import dataclass, field, replace
from typing import Any, Literal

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

    You generally don't need to create `Model` objects directly; they're
    created for you by `Chat*()` functions like [](`~chatlas.ChatOpenAI`) and
    [](`~chatlas.ChatAnthropic`). Use [](`~chatlas.Chat.get_model_object`) to
    get the one a chat is using.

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
        offers more than one way, which currently means Claude. `"auto"` (the
        default) uses the model's native structured output when it has one,
        and a tool call otherwise. `"native"` and `"tool"` force one or the
        other. Models with a single way ignore this.

    Examples
    --------
    ```python
    from chatlas.types import Model

    Model(name="gpt-4.1")
    Model(name="claude-sonnet-4-6", params={"temperature": 0})
    ```
    """

    name: str
    params: StandardModelParams = field(default_factory=StandardModelParams)
    extra_args: dict[str, Any] = field(default_factory=dict)
    structured_output_mode: StructuredOutputMode = "auto"


def copy_model(model: Model) -> Model:
    # `extra_args` is copied shallowly: it may hold live handles (e.g., an MCP
    # ClientSession in Google's `config.tools`) that can't be deep-copied.
    return replace(
        model,
        params=copy.deepcopy(model.params),
        extra_args=model.extra_args.copy(),
    )
