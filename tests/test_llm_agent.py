from unittest.mock import MagicMock, patch

from app.agent.llm_agent import (
    build_system_prompt,
    call_openai_agent,
    map_tool_call_to_op,
)
from app.schemas.edl import EditOpType, RemoveRangeOp, RepeatRangeOp
from tests.test_grid_transformer import create_mock_grid


def test_build_system_prompt():
    grid = create_mock_grid(num_bars=8, bpm=125.0)
    prompt = build_system_prompt(grid)
    assert "Beat Agent" in prompt
    assert "125.0 BPM" in prompt
    assert "TotalBars=8" in prompt


def test_map_tool_call_remove():
    op, err, special = map_tool_call_to_op("remove_range", {"start_bar": 2, "end_bar": 4})
    assert isinstance(op, RemoveRangeOp)
    assert op.start_bar == 2
    assert op.end_bar == 4
    assert err is None


def test_map_tool_call_repeat():
    op, err, special = map_tool_call_to_op("repeat_range", {"start_beat": 1, "end_beat": 16, "times": 3})
    assert isinstance(op, RepeatRangeOp)
    assert op.start_beat == 1
    assert op.times == 3


def test_map_tool_call_pushback():
    op, err, special = map_tool_call_to_op("pushback", {"reason": "Cannot identify boring part without bar positions."})
    assert op is None
    assert "boring" in err


def test_map_tool_call_undo():
    op, err, special = map_tool_call_to_op("undo", {})
    assert special == "UNDO"


@patch("openai.OpenAI")
def test_call_openai_agent(mock_openai_cls):
    mock_client = MagicMock()
    mock_openai_cls.return_value = mock_client

    mock_tool_call = MagicMock()
    mock_tool_call.function.name = "remove_range"
    mock_tool_call.function.arguments = '{"start_bar": 5, "end_bar": 5}'

    mock_choice = MagicMock()
    mock_choice.message.tool_calls = [mock_tool_call]
    mock_choice.message.content = None

    mock_resp = MagicMock()
    mock_resp.choices = [mock_choice]
    mock_client.chat.completions.create.return_value = mock_resp

    grid = create_mock_grid(num_bars=8, bpm=120.0)
    op, err, special = call_openai_agent(
        message="Remove bar 5",
        grid=grid,
        api_key="fake-key",
    )
    assert isinstance(op, RemoveRangeOp)
    assert op.start_bar == 5
