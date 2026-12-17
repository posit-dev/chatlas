"""Parsing tests for Snowflake responses that don't need live credentials."""

import pytest
from chatlas._content import ContentText, ContentToolRequest

pytest.importorskip("snowflake.core")

import snowflake.core.cortex.inference_service._generated.models as models  # noqa: E402
from chatlas._provider_snowflake import SnowflakeProvider  # noqa: E402


def test_structured_text_beside_tool_use_stays_text():
    completion = models.NonStreamingCompleteResponse.from_dict(
        {
            "choices": [
                {
                    "message": {
                        "content_list": [
                            {"type": "text", "text": "Let me check."},
                            {
                                "type": "tool_use",
                                "tool_use_id": "t1",
                                "name": "get_temp",
                                "input": '{"city": "Paris"}',
                            },
                        ]
                    }
                }
            ]
        }
    )
    assert completion is not None
    # _as_turn doesn't touch the connection, so skip __init__ (which needs one).
    provider = object.__new__(SnowflakeProvider)
    turn = provider._as_turn(completion, has_data_model=True)
    assert [type(c) for c in turn.contents] == [ContentText, ContentToolRequest]
