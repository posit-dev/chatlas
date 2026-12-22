from __future__ import annotations

import json
import os
import re
import tempfile
import warnings
from abc import abstractmethod
from datetime import datetime
from typing import (
    TYPE_CHECKING,
    Any,
    Awaitable,
    Callable,
    Generic,
    Iterable,
    Literal,
    Mapping,
    Optional,
    TypeVar,
    cast,
)

import orjson
from openai import AsyncOpenAI, OpenAI
from openai.types.batch import Batch
from pydantic import BaseModel

from ._content import ContentImage, ContentImageRemote
from ._logging import logger
from ._model import Model
from ._provider import (
    BatchStatus,
    ChatCompletionChunkT,
    ChatCompletionDictT,
    ChatCompletionT,
    ModelInfo,
    Provider,
    SubmitInputArgsT,
)
from ._tokens import get_price_info
from ._tools import Tool, ToolBuiltIn
from ._turn import AssistantTurn, Turn
from ._utils import split_http_client_kwargs, wrap_async

if TYPE_CHECKING:
    from openai.types.model import Model as OpenAIModel

    from .types.openai import ChatClientArgs


OpenAIClientT = TypeVar("OpenAIClientT")


def resolve_openai_base_url(
    base_url: Optional[str], kwargs: Optional["ChatClientArgs"]
) -> tuple[str, bool]:
    """
    Resolve the URL the openai client will use.

    In order of precedence: `kwargs["base_url"]` (which overrides `base_url`
    when the client is built), `base_url`, the `OPENAI_BASE_URL` env var (which
    the SDK itself only reads when no URL is passed, and chatlas always passes
    one), then OpenAI's API.

    Also returns whether the URL came from the caller, as opposed to the
    environment or the default.
    """
    caller_url = (kwargs or {}).get("base_url") or base_url
    if caller_url:
        return str(caller_url), True
    env_url = os.environ.get("OPENAI_BASE_URL")
    if env_url:
        # The URL itself isn't logged, since it may contain credentials
        logger.info("Using `base_url` from the OPENAI_BASE_URL env var.")
        return env_url, False
    return "https://api.openai.com/v1", False


def create_openai_client(
    constructor: Callable[..., OpenAIClientT],
    kwargs: Mapping[str, object],
) -> OpenAIClientT:
    # OpenAI supports legacy httpx clients at runtime but omits them from its types.
    return constructor(**cast(Any, kwargs))


def async_api_key(
    api_key: Optional[str | Callable[[], str]],
) -> Optional[str | Callable[[], Awaitable[str]]]:
    # Unlike OpenAI, AsyncOpenAI awaits the result of an `api_key` function.
    return wrap_async(api_key) if callable(api_key) else api_key


# The OpenAI SDK's `Model` type allows extra fields (`model_config = {"extra":
# "allow"}`), so an OpenAI-compatible endpoint's own context-length field
# comes through as a plain attribute even though the SDK doesn't declare it.
# Different endpoints spell it differently: Groq and other generic
# OpenAI-compatible APIs use `context_window`, Mistral and vLLM use
# `max_context_length`/`max_model_len`.
OPENAI_COMPATIBLE_CONTEXT_LENGTH_FIELDS = (
    "context_window",
    "max_context_length",
    "max_model_len",
)


def openai_model_max_context_length(m: "OpenAIModel") -> int | None:
    for field in OPENAI_COMPATIBLE_CONTEXT_LENGTH_FIELDS:
        value = getattr(m, field, None)
        if value is not None:
            return int(value)
    return None


def openai_models_to_info(
    models: Iterable["OpenAIModel"], provider_name: str
) -> list[ModelInfo]:
    """Convert OpenAI SDK `Model` objects into chatlas `ModelInfo` dicts.

    Shared by `OpenAIAbstractProvider.list_models()` and by providers (like
    bedrock-mantle) that need to list models from a different base URL than
    the one their chat client is pointed at.
    """
    res: list[ModelInfo] = []
    for m in models:
        pricing = get_price_info(provider_name, m.id) or {}
        info: ModelInfo = {
            "id": m.id,
            "owned_by": m.owned_by,
            "input": pricing.get("input"),
            "output": pricing.get("output"),
            "cached_input": pricing.get("cached_input"),
            "max_context_length": openai_model_max_context_length(m),
        }
        # DeepSeek compatibility
        if m.created is not None:
            info["created_at"] = datetime.fromtimestamp(m.created).date()
        res.append(info)

    # More recent models first
    res.sort(
        key=lambda x: x.get("created_at", 0),
        reverse=True,
    )

    return res


# Seems there is no native typing support for `files.content()` results
# so mock them based on the docs here
# https://platform.openai.com/docs/guides/batch#5-retrieve-the-results
class BatchResult(BaseModel):
    id: str
    custom_id: str
    # `None` for a request that failed without an HTTP response (e.g. it expired)
    response: Optional[BatchResultResponse] = None
    error: Optional[dict[str, Any]] = None


class BatchResultResponse(BaseModel):
    status_code: int
    request_id: str
    body: dict[str, Any]


def batch_result_body(result: dict[str, Any]) -> dict[str, Any] | None:
    """The response body of a successful batch request, else warn and return None."""
    parsed = BatchResult.model_validate(result)
    response = parsed.response
    if response is None or response.status_code != 200:
        # TODO: offer advice on what to do?
        detail = parsed.error if response is None else response.body
        warnings.warn(f"Batch request failed: {detail}")
        return None
    return response.body


class OpenAIAbstractProvider(
    Provider[
        ChatCompletionT,
        ChatCompletionChunkT,
        ChatCompletionDictT,
        SubmitInputArgsT,
    ],
    Generic[
        ChatCompletionT,
        ChatCompletionChunkT,
        ChatCompletionDictT,
        SubmitInputArgsT,
    ],
):
    """
    Abstract OpenAI provider with logic shared across both the /chat/completions
    and /responses APIs.

    Note that this is an abstract class and should not be used directly. It's
    intended to be subclassed by specific OpenAI provider implementations.
    """

    def __init__(
        self,
        *,
        api_key: Optional[str | Callable[[], str]] = None,
        base_url: str = "https://api.openai.com/v1",
        name: str = "OpenAI",
        kwargs: Optional["ChatClientArgs"] = None,
    ):
        super().__init__(name=name)

        kwargs_full: "ChatClientArgs" = {
            "base_url": base_url,
            **(kwargs or {}),
        }

        # Avoid passing the wrong sync/async client to the OpenAI constructor.
        sync_kwargs, async_kwargs = split_http_client_kwargs(kwargs_full)

        self._client = create_openai_client(OpenAI, {"api_key": api_key, **sync_kwargs})
        self._async_client = create_openai_client(
            AsyncOpenAI, {"api_key": async_api_key(api_key), **async_kwargs}
        )
        self._base_url = str(self._client.base_url)

    def close(self) -> None:
        self._client.close()

    async def close_async(self) -> None:
        self.close()
        await self._async_client.close()

    def list_models(self):
        return openai_models_to_info(self._client.models.list(), self.name)

    def token_count(
        self,
        turns: list[Turn],
        *,
        model: Model,
        tools: dict[str, Tool | ToolBuiltIn],
        data_model: Optional[type[BaseModel]],
    ) -> int:
        try:
            import tiktoken
        except ImportError:
            raise ImportError(
                "The tiktoken package is required for token counting. "
                "Please install it with `pip install tiktoken`."
            )

        encoding = tiktoken.encoding_for_model(model.name)

        image_tokens = 0
        stripped: list[Turn] = []
        for turn in turns:
            image_tokens += sum(
                self._image_token_count(x)
                for x in turn.contents
                if isinstance(x, ContentImage)
            )
            non_images = [x for x in turn.contents if not isinstance(x, ContentImage)]
            if non_images:
                stripped.append(turn.model_copy(update={"contents": non_images}))

        other_full = self._turns_as_inputs(stripped)
        other_tokens = len(encoding.encode(str(other_full)))

        return other_tokens + image_tokens

    async def token_count_async(
        self,
        turns: list[Turn],
        *,
        model: Model,
        tools: dict[str, Tool | ToolBuiltIn],
        data_model: Optional[type[BaseModel]],
    ) -> int:
        return self.token_count(turns, model=model, tools=tools, data_model=data_model)

    @staticmethod
    def _image_token_count(image: ContentImage) -> int:
        if isinstance(image, ContentImageRemote) and image.detail == "low":
            return 85
        else:
            # This is just the max token count for an image The highest possible
            # resolution is 768 x 2048, and 8 tiles of size 512px can fit inside
            # TODO: this is obviously a very conservative estimate and could be improved
            # https://platform.openai.com/docs/guides/vision/calculating-costs
            return 170 * 8 + 85

    def has_batch_support(self) -> bool:
        return True

    def batch_submit(
        self,
        conversations: list[list[Turn]],
        data_model: Optional[type[BaseModel]] = None,
        tools: Optional[dict[str, Tool | ToolBuiltIn]] = None,
        *,
        model: Model,
    ):
        # First put the requests in a file
        # https://platform.openai.com/docs/api-reference/batch/request-input
        # https://platform.openai.com/docs/api-reference/batch
        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
            temp_path = f.name

            for i, turns in enumerate(conversations):
                kwargs = self._chat_perform_args(
                    stream=False,
                    turns=turns,
                    tools=tools or {},
                    data_model=data_model,
                    model=model,
                )

                request = {
                    "custom_id": f"request-{i}",
                    "method": "POST",
                    "url": self._batch_endpoint(),
                    "body": kwargs,
                }

                f.write(orjson.dumps(request).decode() + "\n")

        try:
            with open(temp_path, "rb") as f:
                file_response = self._client.files.create(file=f, purpose="batch")

            batch = self._client.batches.create(
                input_file_id=file_response.id,
                endpoint=self._batch_endpoint(),
                completion_window="24h",
            )

            return batch.model_dump()
        finally:
            os.unlink(temp_path)

    def batch_poll(self, batch):
        batch = Batch.model_validate(batch)
        b = self._client.batches.retrieve(batch.id)
        return b.model_dump()

    def batch_status(self, batch):
        batch = Batch.model_validate(batch)
        counts = batch.request_counts
        total, completed, failed = 0, 0, 0
        if counts is not None:
            total = counts.total
            completed = counts.completed
            failed = counts.failed

        return BatchStatus(
            working=batch.status not in ["completed", "failed", "cancelled", "expired"],
            n_processing=total - completed - failed,
            n_succeeded=completed,
            n_failed=failed,
        )

    def batch_retrieve(self, batch):
        batch = Batch.model_validate(batch)
        # Failed requests are written to a separate error file
        file_ids = [
            x for x in (batch.output_file_id, batch.error_file_id) if x is not None
        ]
        if not file_ids:
            raise ValueError("Batch has no output file")

        results: list[dict[str, Any]] = []
        for file_id in file_ids:
            response = self._client.files.content(file_id)
            for line in response.text.splitlines():
                try:
                    results.append(json.loads(line))
                except json.JSONDecodeError:
                    # Fall back to regex extraction if JSON is malformed
                    results.append(_openai_json_fallback(line))

        # Sort by custom_id to maintain order
        def extract_id(x: str):
            match = re.search(r"-(\d+)$", x)
            return int(match.group(1)) if match else 0

        results.sort(key=lambda x: int(extract_id(x.get("custom_id", ""))))

        return results

    @staticmethod
    @abstractmethod
    def _batch_endpoint() -> Literal["/v1/responses", "/v1/chat/completions"]: ...

    @abstractmethod
    def _chat_perform_args(
        self,
        stream: bool,
        turns: list[Turn],
        tools: dict[str, Tool | ToolBuiltIn],
        data_model: Optional[type[BaseModel]],
        *,
        model: Model,
    ) -> SubmitInputArgsT: ...

    @abstractmethod
    def _turns_as_inputs(self, turns: list[Turn]) -> list[Any]: ...

    @staticmethod
    @abstractmethod
    def _response_as_turn(
        completion: ChatCompletionT, has_data_model: bool
    ) -> AssistantTurn: ...


def _openai_json_fallback(line: str) -> dict[str, Any]:
    """Create a fallback response when JSON parsing fails."""
    return {
        "custom_id": _extract_custom_id(line),
        "response": {"status_code": 500},
    }


def _extract_custom_id(json_string: str) -> str:
    """Extract custom_id from potentially malformed JSON using regex."""
    pattern = r'"custom_id"\s*:\s*"([^"]*)"'
    match = re.search(pattern, json_string)
    if match:
        return match.group(1)
    return ""
