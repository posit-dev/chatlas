from __future__ import annotations

import functools
import importlib.resources as resources
import os
import tempfile
from pathlib import Path
from typing import Annotated

import orjson
import requests
from platformdirs import user_cache_dir
from pydantic import AwareDatetime, Field, TypeAdapter, ValidationError

from ._logging import logger
from ._typing_extensions import NotRequired, TypedDict

PRICES_URL = "https://raw.githubusercontent.com/tidyverse/ellmer/refs/heads/main/data-raw/prices.json"

# The version of ellmer's prices.json format that this version of chatlas reads.
SCHEMA_VERSION = 1

NonNegativeFloat = Annotated[float, Field(ge=0, allow_inf_nan=False)]


class TokenPrice(TypedDict):
    """
    Defines the necessary information to look up pricing for a given turn.
    """

    provider: str
    """The provider name (e.g., "OpenAI", "Anthropic", etc.)"""
    model: str
    """The model name (e.g., "gpt-3.5-turbo", "claude-2", etc.)"""
    cached_input: NotRequired[NonNegativeFloat]
    """The cost per user token in USD per million tokens for cached input"""
    input: NotRequired[NonNegativeFloat]
    """The cost per user token in USD per million tokens (absent for some output-only models, e.g. video generation)"""
    output: NotRequired[NonNegativeFloat]
    """The cost per assistant token in USD per million tokens"""
    variant: NotRequired[str]
    """The pricing variant (e.g., "flex", "priority", "batches")"""


class PriceSnapshot(TypedDict):
    schema_version: int
    updated_at: AwareDatetime
    data: list[TokenPrice]


def update_model_prices() -> bool:
    """
    Download the latest model prices

    Updates the prices chatlas uses, so that costs (e.g., from
    :func:`~chatlas.token_usage`) are available for models released since your
    version of chatlas. The prices are saved to your user cache directory, so they
    also apply to future sessions; the installed package isn't modified.
    Usage that :func:`~chatlas.token_usage` has already recorded without a cost isn't
    updated.

    chatlas never downloads prices on its own, only when you call this function.

    Returns
    -------
    bool
        `True` if newer prices were saved, `False` if prices were already up to date.

    Examples
    --------

    ```python
    import chatlas as ctl

    ctl.update_model_prices()
    ```
    """
    try:
        response = requests.get(PRICES_URL, timeout=30)
        response.raise_for_status()
    except requests.RequestException as e:
        raise RuntimeError(
            f"Couldn't download the latest model prices from {PRICES_URL}. "
            "Your existing prices are unchanged. If this keeps happening, try "
            "updating chatlas."
        ) from e

    latest = parse_prices(response.content)
    if latest["updated_at"] <= prices_get()["updated_at"]:
        return False

    path = prices_cache_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f"{path.name}.")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(response.content)
        os.replace(tmp_name, path)
    except BaseException:
        os.unlink(tmp_name)
        raise
    prices_get.cache_clear()
    return True


@functools.cache
def prices_get() -> PriceSnapshot:
    bundled = prices_bundled()
    cached = prices_cached()
    # Upgrading chatlas can bring in newer prices than an old cache has.
    if cached is None or cached["updated_at"] < bundled["updated_at"]:
        return bundled
    return cached


def prices_bundled() -> PriceSnapshot:
    path = resources.files("chatlas").joinpath("data/prices.json")
    return parse_prices(path.read_bytes())


def prices_cached() -> PriceSnapshot | None:
    path = prices_cache_path()
    try:
        return parse_prices(path.read_bytes())
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as e:
        logger.warning(f"Ignoring cached model prices at {path}: {e}")
        return None


def prices_cache_path() -> Path:
    return Path(user_cache_dir("chatlas")) / "prices.json"


def parse_prices(content: bytes) -> PriceSnapshot:
    try:
        raw = orjson.loads(content)
        version = raw["schema_version"]
        # Checked before validating the rest, which may differ in another version.
        if version == SCHEMA_VERSION:
            return TypeAdapter(PriceSnapshot).validate_python(raw)
        is_newer = version > SCHEMA_VERSION
    except (orjson.JSONDecodeError, ValidationError, KeyError, TypeError) as e:
        raise ValueError("Model pricing data is not in the expected format.") from e

    if is_newer:
        raise ValueError(
            "Model pricing data uses a newer format than this version of chatlas "
            "supports. Update chatlas to use it."
        )
    raise ValueError(
        "Model pricing data uses an older format than this version of chatlas supports."
    )
