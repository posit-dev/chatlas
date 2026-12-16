import pytest
from chatlas._content import (
    ContentCitation,
    ContentJson,
    ContentText,
    ContentThinking,
    ContentToolRequest,
    ContentToolRequestSearch,
    ContentToolResponseSearch,
    WebSource,
)
from chatlas._stream_controller import StreamController
from chatlas._turn import AssistantTurn, UserTurn
from chatlas._turn_accumulator import TurnAccumulator


def test_begin_turn_inserts_partial():
    turns: list = []
    controller = StreamController()
    acc = TurnAccumulator(turns, controller)
    user = UserTurn("hello")
    acc.begin_turn(user)
    assert len(turns) == 2
    assert turns[0] is user
    assert isinstance(turns[1], AssistantTurn)
    assert turns[1].is_partial


def test_update_turn_merges_adjacent_content():
    turns: list = []
    controller = StreamController()
    acc = TurnAccumulator(turns, controller)
    acc.begin_turn(UserTurn("hello"))
    acc._update_turn(ContentText.model_construct(text="a"))
    acc._update_turn(ContentText.model_construct(text="b"))
    assert len(turns[1].contents) == 1
    assert turns[1].contents[0].text == "ab"


@pytest.mark.parametrize(
    "first,second",
    [
        (ContentToolRequestSearch(query="a"), ContentToolRequestSearch(query="b")),
        (
            ContentToolRequest(id="1", name="f", arguments={}),
            ContentToolRequest(id="2", name="f", arguments={}),
        ),
        (ContentJson(value={"a": 1}), ContentJson(value={"b": 2})),
    ],
)
def test_update_turn_appends_non_mergeable_adjacent_content(first, second):
    # Same-typed content with no __add__ must append. `contents[-1] + content`
    # would raise TypeError rather than returning NotImplemented.
    turns: list = []
    acc = TurnAccumulator(turns, StreamController())
    acc.begin_turn(UserTurn("hello"))
    acc._update_turn(first)
    acc._update_turn(second)
    contents = turns[1].contents
    assert contents == [first, second]


def test_update_turn_keeps_two_consecutive_complete_thinking_blocks_separate():
    # Each complete ContentThinking (e.g. two consecutive redacted_thinking
    # blocks) carries its own opaque payload in `extra`. ContentThinking.__add__
    # exists for merging a delta-accumulated block, but applying it here would
    # keep only the second block's `extra`, silently discarding the first's
    # encrypted payload if the stream were cancelled right after -- the partial
    # turn is built solely from these appends/merges.
    turns: list = []
    acc = TurnAccumulator(turns, StreamController())
    acc.begin_turn(UserTurn("hello"))
    first = ContentThinking(thinking="", extra={"data": "first-encrypted"})
    second = ContentThinking(thinking="", extra={"data": "second-encrypted"})
    acc._update_turn(first)
    acc._update_turn(second)
    contents = turns[1].contents
    assert contents == [first, second]


def test_complete_turn_replaces_partial():
    turns: list = []
    controller = StreamController()
    acc = TurnAccumulator(turns, controller)
    acc.begin_turn(UserTurn("hello"))
    full_turn = AssistantTurn("response", tokens=(10, 5, 0))
    acc.complete_turn(full_turn)
    assert turns[1] is full_turn
    assert not turns[1].is_partial


def test_complete_turn_skipped_when_cancelled():
    turns: list = []
    controller = StreamController()
    acc = TurnAccumulator(turns, controller)
    acc.begin_turn(UserTurn("hello"))
    controller.cancel()
    full_turn = AssistantTurn("response", tokens=(10, 5, 0))
    acc.complete_turn(full_turn)
    assert turns[1].is_partial


def test_finalize_turn_stamps_reason():
    turns: list = []
    controller = StreamController()
    acc = TurnAccumulator(turns, controller)
    acc.begin_turn(UserTurn("hello"))
    acc._update_turn(ContentText.model_construct(text="a"))
    acc._update_turn(ContentText.model_construct(text="b"))
    acc.finalize_turn()
    assert turns[1].is_partial
    assert turns[1].partial_reason == "interrupted"
    # Content was already merged inline by _update_turn
    assert len(turns[1].contents) == 1
    assert turns[1].contents[0].text == "ab"


def test_finalize_turn_uses_controller_reason():
    turns: list = []
    controller = StreamController()
    acc = TurnAccumulator(turns, controller)
    acc.begin_turn(UserTurn("hello"))
    acc._update_turn(ContentText.model_construct(text="partial"))
    controller.cancel(reason="user stopped")
    acc.finalize_turn()
    assert turns[1].partial_reason == "user stopped"


def test_finalize_turn_noops_after_complete():
    turns: list = []
    controller = StreamController()
    acc = TurnAccumulator(turns, controller)
    acc.begin_turn(UserTurn("hello"))
    full_turn = AssistantTurn("response", tokens=(10, 5, 0))
    acc.complete_turn(full_turn)
    acc.finalize_turn()
    assert turns[1] is full_turn
    assert not turns[1].is_partial


def _acc() -> TurnAccumulator:
    turns: list = []
    acc = TurnAccumulator(turns, StreamController())
    acc.begin_turn(UserTurn("hi"))
    return acc


def test_process_content_yields_citation_in_all_mode():
    acc = _acc()
    cit = ContentCitation(source=WebSource(url="https://a.com"))
    out = list(acc.process_content(cit, None, "all", lambda x: None))
    assert out == [cit]


def test_process_content_yields_search_results_in_all_mode():
    acc = _acc()
    res = ContentToolResponseSearch(sources=[WebSource(url="https://a.com")])
    out = list(acc.process_content(res, None, "all", lambda x: None))
    assert out == [res]


def test_process_content_text_mode_does_not_yield_citation():
    acc = _acc()
    cit = ContentCitation(source=WebSource(url="https://a.com"))
    out = list(acc.process_content(cit, None, "text", lambda x: None))
    assert out == []


def test_process_content_emits_and_yields_complete_thinking_block():
    # A redacted_thinking block arrives whole (no deltas), so stream_content
    # returns a complete ContentThinking rather than a ContentThinkingDelta.
    # It must still reach the live display and (in "all" mode) the caller --
    # `display_text()` returns "" for it, which is falsy, so this isn't just
    # the plain-text fallback path.
    acc = _acc()
    thinking = ContentThinking(thinking="", extra={"data": "encrypted"})
    emitted = []
    out = list(acc.process_content(thinking, "", "all", emitted.append))
    assert emitted == [thinking]
    assert out == [thinking]


def test_process_content_text_mode_still_emits_complete_thinking_block():
    acc = _acc()
    thinking = ContentThinking(thinking="", extra={"data": "encrypted"})
    emitted = []
    out = list(acc.process_content(thinking, "", "text", emitted.append))
    assert emitted == [thinking]
    assert out == []
