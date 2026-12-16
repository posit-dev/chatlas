from __future__ import annotations

from typing import Callable, Literal, Sequence

from ._content import (
    PROVIDER_ANNOTATION_TYPES,
    Content,
    ContentThinking,
    ContentThinkingDelta,
)
from ._stream_controller import StreamController
from ._turn import AssistantTurn, Turn, UserTurn


class TurnAccumulator:
    """
    Manages the lifecycle of one streaming assistant turn.

    Mirrors ellmer's TurnAccumulator R6 class. The stages are:

    1. ``begin_turn(user_turn)`` — insert user + partial assistant into turns
    2. ``process_content(content, ...)`` — append content, handle thinking
       phase boundaries, emit display text, and return items to yield
    3. ``flush_thinking(...)`` — close an unterminated thinking block after the loop
    4. ``complete_turn(turn)`` — replace partial with the full turn (skipped if cancelled)
    5. ``finalize_turn()`` — called from ``finally``; stamps the cancellation
       reason if the turn is still partial
    """

    def __init__(
        self,
        turns: list[Turn],
        controller: StreamController,
    ):
        self._turns = turns
        self._controller = controller
        self._turn_idx: int | None = None
        self._inside_thinking: bool = False

    def begin_turn(self, user_turn: UserTurn) -> None:
        """Insert user turn and a partial assistant placeholder."""
        partial: AssistantTurn = AssistantTurn([], partial_reason="interrupted")
        self._turns.extend([user_turn, partial])
        self._turn_idx = len(self._turns) - 1

    def process_content(
        self,
        content: Content,
        text: str | None,
        content_mode: Literal["text", "all"],
        emit: Callable[[str | Content], None],
    ) -> Sequence[str | Content]:
        """Append content to the turn, emit display text, return items to yield."""
        self._update_turn(content)

        items: list[str | Content] = []

        if isinstance(content, ContentThinkingDelta) and not self._inside_thinking:
            content = ContentThinkingDelta(thinking=content.thinking, phase="start")
            self._inside_thinking = True
        elif not isinstance(content, ContentThinkingDelta) and self._inside_thinking:
            end = ContentThinkingDelta(thinking="", phase="end")
            emit(end)
            if content_mode == "all":
                items.append(end)
            self._inside_thinking = False

        # Reasoning goes to the display as the content object itself: the display
        # needs the `phase` to know where the block starts and ends, and each
        # backend renders reasoning differently from ordinary text. A complete
        # `ContentThinking` (e.g. Anthropic's redacted_thinking, which arrives
        # whole with no deltas) goes through the same path: `display_text()`
        # returns its `thinking`, which is empty and therefore falsy, so it
        # would otherwise fall through unemitted.
        if isinstance(content, (ContentThinkingDelta, ContentThinking)):
            emit(content)
            if content_mode == "all":
                items.append(content)
        elif text:
            emit(text)
            items.append(text)

        # These are display content in their own right (the web-activity panel),
        # not text, so they go to the display as the content object itself.
        if isinstance(content, PROVIDER_ANNOTATION_TYPES):
            emit(content)
            if content_mode == "all":
                items.append(content)

        return items

    def flush_thinking(
        self,
        content_mode: Literal["text", "all"],
        emit: Callable[[str | Content], None],
    ) -> Sequence[str | Content]:
        """Close the thinking block if the stream ended mid-thinking."""
        if not self._inside_thinking:
            return []
        self._inside_thinking = False
        end = ContentThinkingDelta(thinking="", phase="end")
        emit(end)
        if content_mode == "all":
            return [end]
        return []

    def complete_turn(self, turn: AssistantTurn) -> None:
        """Replace the partial turn with the completed turn (no-op if cancelled)."""
        if self._turn_idx is None:
            raise RuntimeError("complete_turn called before begin_turn")
        if self._controller.cancelled:
            return
        self._turns[self._turn_idx] = turn

    def finalize_turn(self) -> None:
        """
        Safety net — called from ``finally``.

        If the turn is still partial (i.e., ``complete_turn`` was never called
        or was skipped because of cancellation), stamp the cancellation reason.
        Content merging is handled incrementally by ``_update_turn``.
        """
        if self._turn_idx is None:
            return
        turn = self._turns[self._turn_idx]
        if not isinstance(turn, AssistantTurn) or not turn.is_partial:
            return
        if self._controller.cancelled:
            turn.partial_reason = self._controller.reason

    def _update_turn(self, content: Content) -> None:
        """Append or merge streamed content into the partial turn."""
        if self._turn_idx is None:
            raise RuntimeError("_update_turn called before begin_turn")
        contents = self._turns[self._turn_idx].contents
        # Only content that opts in via __add__ (text, thinking deltas) merges
        # with its predecessor; everything else appends, since two tool
        # requests aren't one tool request. Testing for __add__ rather than
        # catching TypeError keeps a genuine bug inside __add__ from silently
        # degrading into an append.
        #
        # A complete ContentThinking (e.g. a redacted_thinking block, which
        # arrives whole rather than as deltas) is excluded even though it
        # defines __add__: that method exists for merging delta-accumulated
        # text, and applying it to two separately-arrived complete blocks
        # would keep only the second one's `extra`, discarding the first's
        # opaque payload.
        if (
            contents
            and type(contents[-1]) is type(content)
            and hasattr(content, "__add__")
            and not isinstance(content, ContentThinking)
        ):
            contents[-1] = contents[-1] + content  # type: ignore[operator]
            return
        # Content is the base class; contents is typed as list[ContentUnion]
        # (discriminated union). At runtime all Content subclasses are ContentUnion
        # members, so the append is safe.
        contents.append(content)  # type: ignore[arg-type]
