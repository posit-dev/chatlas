import pytest
from chatlas import ChatAnthropic
from chatlas._round import Round, get_rounds
from chatlas._turn import AssistantTurn, SystemTurn, Turn, UserTurn
from chatlas.types import ContentToolRequest, ContentToolResult


def tool_request_turn() -> AssistantTurn:
    req = ContentToolRequest(id="x1", name="my_tool", arguments={})
    return AssistantTurn([req])


def tool_result_turn() -> UserTurn:
    req = ContentToolRequest(id="x1", name="my_tool", arguments={})
    res = ContentToolResult(id="x1", name="my_tool", arguments={}, value=1, request=req)
    return UserTurn([res])


def test_get_rounds_groups_a_simple_round():
    turns: list[Turn] = [UserTurn("Hi"), AssistantTurn("Hello")]
    rounds = get_rounds(turns)

    assert len(rounds) == 1
    assert isinstance(rounds[0], Round)
    assert rounds[0].input == [UserTurn("Hi")]
    assert rounds[0].response == [AssistantTurn("Hello")]
    assert rounds[0].complete is True


def test_get_rounds_groups_a_tool_calling_loop_into_one_round():
    turns: list[Turn] = [
        UserTurn("Hi"),
        tool_request_turn(),
        tool_result_turn(),
        AssistantTurn("Done"),
    ]
    rounds = get_rounds(turns)

    assert len(rounds) == 1
    assert rounds[0].input == [UserTurn("Hi")]
    assert len(rounds[0].response) == 3
    assert rounds[0].complete is True


def test_round_ending_on_a_tool_result_turn_is_incomplete():
    turns: list[Turn] = [UserTurn("Hi"), tool_request_turn(), tool_result_turn()]
    rounds = get_rounds(turns)

    assert len(rounds) == 1
    assert rounds[0].complete is False


def test_round_ending_on_a_partial_assistant_turn_is_incomplete():
    turns: list[Turn] = [
        UserTurn("Hi"),
        AssistantTurn("Par", partial_reason="interrupted"),
    ]
    rounds = get_rounds(turns)

    assert len(rounds) == 1
    assert rounds[0].complete is False


def test_round_with_pending_tool_request_is_incomplete():
    turns: list[Turn] = [UserTurn("Hi"), tool_request_turn()]
    rounds = get_rounds(turns)

    assert len(rounds) == 1
    assert rounds[0].complete is False


def test_get_rounds_groups_multiple_rounds_correctly():
    turns: list[Turn] = [
        UserTurn("Hi"),
        AssistantTurn("Hello"),
        UserTurn("Bye"),
        AssistantTurn("Goodbye"),
    ]
    rounds = get_rounds(turns)

    assert len(rounds) == 2
    assert rounds[0].input == [UserTurn("Hi")]
    assert rounds[1].input == [UserTurn("Bye")]
    assert rounds[0].complete is True
    assert rounds[1].complete is True


def test_get_rounds_of_empty_list_returns_empty_list():
    assert get_rounds([]) == []


def test_a_lone_system_turn_becomes_a_round_with_no_user_turn():
    rounds = get_rounds([SystemTurn("Be nice")])

    assert len(rounds) == 1
    assert rounds[0].input == [SystemTurn("Be nice")]
    assert rounds[0].response == []
    assert rounds[0].complete is False


def test_a_leading_system_turn_is_folded_into_the_first_rounds_input():
    turns: list[Turn] = [
        SystemTurn("Be nice"),
        UserTurn("Hi"),
        AssistantTurn("Hello"),
    ]
    rounds = get_rounds(turns)

    assert len(rounds) == 1
    assert rounds[0].input == [SystemTurn("Be nice"), UserTurn("Hi")]
    assert rounds[0].response == [AssistantTurn("Hello")]


def test_an_interleaved_system_turn_starts_a_new_round():
    turns: list[Turn] = [
        UserTurn("Hi"),
        AssistantTurn("Hello"),
        SystemTurn("Be terse"),
        UserTurn("Bye"),
        AssistantTurn("Goodbye"),
    ]
    rounds = get_rounds(turns)

    assert len(rounds) == 2
    assert rounds[0].input == [UserTurn("Hi")]
    assert rounds[1].input == [SystemTurn("Be terse"), UserTurn("Bye")]


def test_consecutive_user_turns_are_merged_into_one_rounds_input():
    turns: list[Turn] = [UserTurn("A"), UserTurn("B"), AssistantTurn("C")]
    rounds = get_rounds(turns)

    assert len(rounds) == 1
    assert rounds[0].input == [UserTurn("A"), UserTurn("B")]
    assert rounds[0].response == [AssistantTurn("C")]


def test_a_response_turn_with_no_preceding_input_turn_raises():
    with pytest.raises(ValueError, match="no preceding input turn"):
        get_rounds([AssistantTurn("Orphaned")])


def test_chat_get_rounds_excludes_system_prompt_by_default():
    chat = ChatAnthropic(system_prompt="Be nice")
    chat.set_turns([UserTurn("Hi"), AssistantTurn("Hello")])

    rounds = chat.get_rounds()
    assert len(rounds) == 1
    assert rounds[0].input == [UserTurn("Hi")]

    rounds_with_system = chat.get_rounds(include_system_prompt=True)
    assert len(rounds_with_system) == 1
    assert rounds_with_system[0].input == [SystemTurn("Be nice"), UserTurn("Hi")]


def test_chat_get_last_round_includes_system_prompt_by_default():
    chat = ChatAnthropic(system_prompt="Be nice")
    chat.set_turns(
        [
            UserTurn("Hi"),
            AssistantTurn("Hello"),
            UserTurn("Bye"),
            AssistantTurn("Goodbye"),
        ]
    )

    last = chat.get_last_round()
    assert last is not None
    assert last.input == [UserTurn("Bye")]
    assert last.response == [AssistantTurn("Goodbye")]


def test_chat_get_last_round_returns_none_for_empty_chat():
    chat = ChatAnthropic()
    assert chat.get_last_round() is None


def test_round_model_dump_round_trip_preserves_assistant_metadata_and_type():
    turns: list[Turn] = [
        UserTurn("Hi"),
        AssistantTurn("Hello", tokens=(1, 2, 3), finish_reason="success", cost=0.01),
    ]
    round_ = get_rounds(turns)[0]
    assert round_.complete is True

    restored = Round.model_validate(round_.model_dump())

    assert isinstance(restored.response[0], AssistantTurn)
    assert restored.response[0].tokens == (1, 2, 3)
    assert restored.response[0].finish_reason == "success"
    assert restored.response[0].cost == 0.01
    assert restored.complete is True
