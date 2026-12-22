"""
Batch chat processing for submitting multiple requests simultaneously.

This module provides functionality for submitting multiple chat requests
in batches to providers that support it (currently OpenAI, Anthropic,
Google, and Groq). Batch processing can take up to 24 hours but offers
significant cost savings (up to 50% less than regular requests).
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import TypeVar, Union

from pydantic import BaseModel

from ._batch_job import BatchJob, ContentT
from ._chat import Chat
from ._turn import AssistantTurn, StructuredOutputError, warn_extraction_failures

ChatT = TypeVar("ChatT", bound=Chat)
BaseModelT = TypeVar("BaseModelT", bound=BaseModel)


def batch_chat(
    chat: ChatT,
    prompts: list[ContentT] | list[list[ContentT]],
    path: Union[str, Path],
    wait: bool = True,
) -> list[ChatT | None] | None:
    """
    Submit multiple chat requests in a batch.

    This function allows you to submit multiple chat requests simultaneously
    using provider batch APIs (currently OpenAI, Anthropic, Google, and Groq).
    Batch processing can take up to 24 hours but offers significant cost savings.

    Batch requests can use built-in tools that the provider runs, like
    `tool_web_search()`, but not tools that run Python functions, like those
    added with `.register_tool()`.

    Parameters
    ----------
    chat
        Chat instance to use for the batch
    prompts
        List of prompts to process. Each can be a string or list of strings.
    path
        Path to file (with .json extension) to store batch state
    wait
        If True, wait for batch to complete. If False, return None if incomplete.

    Returns
    -------
    List of Chat objects (one per prompt) if complete, None if wait=False and incomplete.
    Individual Chat objects may be None if their request failed.

    Example
    -------

    ```python
    from chatlas import ChatOpenAI

    chat = ChatOpenAI()
    prompts = [
        "What's the capital of France?",
        "What's the capital of Germany?",
        "What's the capital of Italy?",
    ]

    chats = batch_chat(chat, prompts, "capitals.json")
    for i, result_chat in enumerate(chats):
        if result_chat:
            print(f"Prompt {i + 1}: {result_chat.get_last_turn().text}")
    ```
    """
    job = BatchJob(chat, prompts, path, wait=wait)
    if job.step_until_done() is None:
        return None

    chats = []
    assistant_turns = job.result_turns()
    for user, assistant in zip(job.user_turns, assistant_turns):
        if isinstance(assistant, AssistantTurn):
            new_chat = copy.deepcopy(chat)
            new_chat.add_turn(user)
            new_chat.add_turn(assistant)
            chats.append(new_chat)
        else:
            chats.append(None)

    return chats


def batch_chat_text(
    chat: Chat,
    prompts: list[ContentT] | list[list[ContentT]],
    path: Union[str, Path],
    wait: bool = True,
) -> list[str | None] | None:
    """
    Submit multiple chat requests in a batch and return text responses.

    This is a convenience function that returns just the text of the responses
    rather than full Chat objects.

    Batch requests can use built-in tools that the provider runs, like
    `tool_web_search()`, but not tools that run Python functions, like those
    added with `.register_tool()`.

    Parameters
    ----------
    chat
        Chat instance to use for the batch
    prompts
        List of prompts to process
    path
        Path to file (with .json extension) to store batch state
    wait
        If True, wait for batch to complete. If False, return None if incomplete.

    Return
    ------
    List of text responses (or None for failed requests), or None if
    wait=False and incomplete.
    """
    chats = batch_chat(chat, prompts, path, wait=wait)

    if chats is None:
        return None

    texts = []
    for x in chats:
        if x is None:
            texts.append(None)
            continue
        last_turn = x.get_last_turn()
        if last_turn is None:
            texts.append(None)
            continue
        texts.append(last_turn.text)

    return texts


def batch_chat_structured(
    chat: Chat,
    prompts: list[ContentT] | list[list[ContentT]],
    path: Union[str, Path],
    data_model: type[BaseModelT],
    wait: bool = True,
) -> list[BaseModelT | None] | None:
    """
    Submit multiple structured data requests in a batch.

    Batch requests can use built-in tools that the provider runs, like
    `tool_web_search()`, but not tools that run Python functions, like those
    added with `.register_tool()`.

    Parameters
    ----------
    chat
        Chat instance to use for the batch
    prompts
        List of prompts to process
    path
        Path to file (with .json extension) to store batch state
    data_model
        Pydantic model class for structured responses
    wait
        If True, wait for batch to complete. If False, return None if incomplete.

    Return
    ------
    List of structured data objects (or None for a failed request, or one
    whose response couldn't be converted to `data_model`), or None if
    wait=False and incomplete.
    """
    job = BatchJob(chat, prompts, path, data_model=data_model, wait=wait)
    if job.step_until_done() is None:
        return None

    results = [
        structured_result_from_turn(turn, data_model) for turn in job.result_turns()
    ]
    warn_extraction_failures(
        {i: r for i, r in enumerate(results) if isinstance(r, Exception)},
        len(results),
    )
    return [None if isinstance(r, Exception) else r for r in results]


def structured_result_from_turn(
    turn: AssistantTurn | StructuredOutputError | None,
    data_model: type[BaseModelT],
) -> BaseModelT | ValueError | None:
    if not isinstance(turn, AssistantTurn):
        return turn

    try:
        return data_model.model_validate(Chat._extract_turn_json(turn))
    except ValueError as e:
        return e


def batch_chat_completed(
    chat: Chat,
    prompts: list[ContentT] | list[list[ContentT]],
    path: Union[str, Path],
) -> bool:
    """
    Check if a batch job is completed without waiting.

    Parameters
    ----------
    chat
        Chat instance used for the batch
    prompts
        List of prompts used for the batch
    path
        Path to batch state file

    Returns
    -------
    True if batch is complete, False otherwise
    """
    job = BatchJob(chat, prompts, path, wait=False)
    stage = job.stage

    if stage == "submitting":
        return False
    elif stage == "waiting":
        status = job._poll()
        return not status.working
    elif stage == "retrieving" or stage == "done":
        return True
    else:
        raise ValueError(f"Unknown batch stage: {stage}")
