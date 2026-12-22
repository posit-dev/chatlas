from __future__ import annotations

import copy
import importlib.resources as resources
import re
from threading import Lock
from typing import TYPE_CHECKING

import orjson

from ._logging import logger
from ._typing_extensions import NotRequired, TypedDict

if TYPE_CHECKING:
    from ._provider import Provider


class TokenUsage(TypedDict):
    """
    Token usage for a given provider (name).
    """

    name: str
    model: str
    input: int
    output: int
    cached_input: int
    cost: float | None


class ThreadSafeTokenCounter:
    def __init__(self):
        self._lock = Lock()
        self._tokens: dict[str, TokenUsage] = {}

    def log_tokens(
        self,
        name: str,
        model_name: str,
        tokens: tuple[int, int, int],
        cost: float | None,
    ) -> None:
        logger.info(
            f"Provider '{name}' generated a response of {tokens[1]} tokens "
            f"from an input of {tokens[0]} tokens and {tokens[2]} cached input tokens."
        )

        with self._lock:
            if name not in self._tokens:
                self._tokens[name] = {
                    "name": name,
                    "model": model_name,
                    "input": tokens[0],
                    "output": tokens[1],
                    "cached_input": tokens[2],
                    "cost": cost,
                }
            else:
                self._tokens[name]["input"] += tokens[0]
                self._tokens[name]["output"] += tokens[1]
                self._tokens[name]["cached_input"] += tokens[2]
                if cost is not None:
                    old_cost = self._tokens[name]["cost"]
                    if old_cost is None:
                        self._tokens[name]["cost"] = cost
                    else:
                        self._tokens[name]["cost"] = old_cost + cost

    def get_usage(self) -> list[TokenUsage] | None:
        with self._lock:
            if not self._tokens:
                return None
            # Create a deep copy to avoid external modifications
            return copy.deepcopy(list(self._tokens.values()))


# Global instance
_token_counter = ThreadSafeTokenCounter()


def tokens_log(
    provider: "Provider",
    model_name: str,
    tokens: tuple[int, int, int],
    cost: float | None,
) -> None:
    """
    Log token usage for a provider in a thread-safe manner.

    Parameters
    ----------
    provider
        The provider instance
    model_name
        The name of the model that used the tokens
    tokens
        A tuple of (input_tokens, output_tokens, cached_tokens)
    cost
        The turn's cost (from `Provider.value_cost()`), which accounts for
        pricing the tokens alone can't, such as service tiers and Anthropic's
        cache-write premium.
    """
    _token_counter.log_tokens(provider.name, model_name, tokens, cost)


def tokens_reset() -> None:
    """
    Reset the token usage counter
    """
    global _token_counter  # noqa: PLW0603
    _token_counter = ThreadSafeTokenCounter()


class TokenPrice(TypedDict):
    """
    Defines the necessary information to look up pricing for a given turn.
    """

    provider: str
    """The provider name (e.g., "OpenAI", "Anthropic", etc.)"""
    model: str
    """The model name (e.g., "gpt-3.5-turbo", "claude-2", etc.)"""
    cached_input: NotRequired[float]
    """The cost per user token in USD per million tokens for cached input"""
    input: NotRequired[float]
    """The cost per user token in USD per million tokens (absent for some output-only models, e.g. video generation)"""
    output: NotRequired[float]
    """The cost per assistant token in USD per million tokens"""
    variant: NotRequired[str]
    """The pricing variant (e.g., "flex", "priority", "batches")"""


# Load in pricing pulled from ellmer. ellmer's prices.json is an object with
# metadata (schema_version, min_ellmer_version, updated_at) wrapping the
# actual price list under "data".
f = resources.files("chatlas").joinpath("data/prices.json").read_text(encoding="utf-8")
pricing_list: list[TokenPrice] = orjson.loads(f)["data"]


def get_price_info(name: str, model_name: str, variant: str = "") -> TokenPrice | None:
    """
    Get token pricing information given a provider name and model name

    Note
    ----
    Only a subset of providers and models and currently supported.
    The pricing information derives from ellmer.

    Parameters
    ----------
    name
        The provider name (e.g., "OpenAI", "Anthropic", etc.)
    model_name
        The model name (e.g., "gpt-5.4", "claude-sonnet-4-6", etc.)
    variant
        The pricing variant (e.g., "flex", "priority"). Defaults to "" (standard pricing).

    Returns
    -------
    TokenPrice | None
    """
    # First, try to find an exact match with the variant
    result = next(
        (
            item
            for item in pricing_list
            if item["provider"] == name
            and item["model"] == model_name
            and item.get("variant", "") == variant
        ),
        None,
    )

    # If no exact match and variant was specified, fall back to baseline (empty variant)
    if result is None and variant:
        result = next(
            (
                item
                for item in pricing_list
                if item["provider"] == name
                and item["model"] == model_name
                and item.get("variant", "") == ""
            ),
            None,
        )

    return result


# Some models charge more once a request's prompt passes a size threshold
# (e.g. "above_200k_tokens", "above_272k_tokens_priority") -- the suffix after
# "above_<N>k_tokens" is the same variant the request would otherwise use.
LONG_PROMPT_VARIANT_RE = re.compile(r"^above_(\d+)k_tokens(?:_(.+))?$")


def long_prompt_variant(
    name: str, model_name: str, variant: str, prompt_tokens: int
) -> str:
    """
    The pricing variant to use once `prompt_tokens` crosses this model's
    long-prompt threshold, or `variant` unchanged if there is no such tier or
    `prompt_tokens` doesn't exceed it.
    """
    # Providers sometimes report a variant name (e.g. OpenAI's service_tier
    # "default") that has no row of its own and falls back to the baseline
    # ("") price -- match the long-prompt tier the same way get_price_info()
    # would resolve the baseline.
    has_own_row = any(
        item["provider"] == name
        and item["model"] == model_name
        and item.get("variant", "") == variant
        for item in pricing_list
    )
    suffix = variant if has_own_row else ""

    best_variant = variant
    best_threshold = -1
    for item in pricing_list:
        if item["provider"] != name or item["model"] != model_name:
            continue
        match = LONG_PROMPT_VARIANT_RE.match(item.get("variant", ""))
        if match is None or (match.group(2) or "") != suffix:
            continue
        threshold = int(match.group(1)) * 1000
        if prompt_tokens > threshold and threshold > best_threshold:
            best_threshold = threshold
            best_variant = item.get("variant", "")
    return best_variant


def get_token_cost(
    name: str,
    model_name: str,
    tokens: tuple[float, int, int],
    variant: str = "",
    *,
    prompt_tokens: int | None = None,
) -> float | None:
    """
    Compute the cost of a turn.

    Parameters
    ----------
    name
        The provider name (e.g., "OpenAI", "Anthropic", etc.)
    model_name
        The model name (e.g., "gpt-5.4", "claude-sonnet-4-6", etc.)
    tokens
        A tuple of (input_tokens, output_tokens, cached_input_tokens). Input
        can include a fractional token equivalent for cache-write premiums.
    variant
        The pricing variant (e.g., "flex", "priority"). Defaults to "" (standard pricing).
    prompt_tokens
        The request's real prompt size (input tokens plus cached-read and
        cache-write tokens, excluding any cache-write premium), used to pick a
        model's long-prompt pricing tier (e.g. Gemini 2.5 Pro above 200k
        tokens) when one applies. Omit when the caller doesn't know the real
        prompt size, or the model has no such tier.

    Returns
    -------
    float | None
        The cost of the turn in USD, or None if the cost could not be calculated.
    """
    if prompt_tokens is not None:
        variant = long_prompt_variant(name, model_name, variant, prompt_tokens)

    price = get_price_info(name, model_name, variant)
    if price is None:
        return None
    input_price = tokens[0] * (price.get("input", 0) / 1e6)
    output_price = tokens[1] * (price.get("output", 0) / 1e6)
    cached_price = tokens[2] * (price.get("cached_input", 0) / 1e6)
    return input_price + output_price + cached_price


def token_usage() -> list[TokenUsage] | None:
    """
    Report on token usage in the current session

    Call this function to find out the cumulative number of tokens that you
    have sent and received in the current session. The price will be shown if known

    Returns
    -------
    list[TokenUsage] | None
        A list of dictionaries with the following keys: "name", "input", "output", and "cost".
        If no cost data is available for the name/model combination chosen, then "cost" will be None.
        If no tokens have been logged, then None is returned.
    """
    return _token_counter.get_usage()
