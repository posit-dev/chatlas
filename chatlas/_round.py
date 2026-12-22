from __future__ import annotations

from typing import Sequence

from pydantic import BaseModel, ConfigDict, Field

from ._content import ContentToolRequest, ContentToolResult
from ._turn import AssistantTurn, SystemTurn, Turn, TurnUnion, UserTurn

__all__ = ("Round",)


class Round(BaseModel):
    """
    A logical round of conversation.

    A `Round` groups a user [](`~chatlas.Turn`) with the assistant and
    tool-result turns that follow it -- i.e., everything that happens in
    response to one user message, including any tool-calling loop. Rounds are
    an alternative, read-only view of a [](`~chatlas.Chat`)'s flat turn
    history: use [](`~chatlas.Chat.get_rounds`) and
    [](`~chatlas.Chat.get_last_round`) to retrieve them. Nothing is
    duplicated or re-derived -- a `Round`'s turns are the same `Turn` objects
    held by the chat.

    Parameters
    ----------
    input
        The input-side turns that begin the round: the turns between the end
        of the previous round and the user turn that triggered this one. In
        the common case this is a single user turn, but a system turn
        immediately preceding it is folded in here too.
    response
        The assistant and tool-result turns that followed `input`.

    See Also
    --------
    - :class:`~chatlas.Turn`: The flat, provider-facing representation that
      `Round`s are derived from.
    """

    input: list[TurnUnion]
    response: list[TurnUnion] = Field(default_factory=list)
    model_config = ConfigDict(arbitrary_types_allowed=True)

    @property
    def complete(self) -> bool:
        """
        Whether this round has finished.

        `True` if `response` is non-empty and ends with a finished (i.e., not
        partial) assistant turn that isn't waiting on a tool result.
        """
        if not self.response:
            return False

        last = self.response[-1]
        if not isinstance(last, AssistantTurn) or last.is_partial:
            return False

        return not any(isinstance(c, ContentToolRequest) for c in last.contents)

    def __str__(self) -> str:
        return "\n".join(str(turn) for turn in (*self.input, *self.response))

    def __repr__(self):
        return self.__str__()

    def _repr_markdown_(self):
        return self.__str__()


def get_rounds(turns: Sequence[Turn]) -> list[Round]:
    """
    Group a flat list of turns into logical conversation `Round`s.

    A new round starts at each run of consecutive input turns (system turns
    and non-tool-result user turns); everything else is gathered into that
    round's `response`.
    """
    if not turns:
        return []

    if not is_input_turn(turns[0]):
        raise ValueError(
            "Found a response turn with no preceding input turn to start a round."
        )

    rounds: list[Round] = []
    current_input: list[TurnUnion] = []
    current_response: list[TurnUnion] = []
    prev_is_input = False

    for raw_turn in turns:
        turn = as_turn_union(raw_turn)
        is_input = is_input_turn(turn)
        # A new round starts at the first input turn of each run of input
        # turns, so consecutive input turns (e.g. a system turn followed by
        # a user turn) are gathered into a single round's `input`.
        if is_input and not prev_is_input and (current_input or current_response):
            rounds.append(Round(input=current_input, response=current_response))
            current_input, current_response = [], []
        (current_input if is_input else current_response).append(turn)
        prev_is_input = is_input

    rounds.append(Round(input=current_input, response=current_response))
    return rounds


def as_turn_union(turn: Turn) -> TurnUnion:
    """Narrow a `Turn` to the concrete subclass every real turn is."""
    if isinstance(turn, (SystemTurn, UserTurn, AssistantTurn)):
        return turn
    raise TypeError(f"Unexpected turn subclass: {type(turn).__name__}")


def is_tool_result_turn(turn: Turn) -> bool:
    """Whether `turn` is a user turn that holds only tool results."""
    return (
        isinstance(turn, UserTurn)
        and len(turn.contents) > 0
        and all(isinstance(c, ContentToolResult) for c in turn.contents)
    )


def is_input_turn(turn: Turn) -> bool:
    """Whether `turn` begins a round: a system turn, or a real user turn."""
    return isinstance(turn, SystemTurn) or (
        isinstance(turn, UserTurn) and not is_tool_result_turn(turn)
    )
