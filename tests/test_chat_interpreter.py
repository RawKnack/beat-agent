from app.analysis.edl.interpreter import (
    generate_echo_statement,
    parse_natural_language_command,
)
from app.schemas.edl import EditOpType, FadeOp, RemoveRangeOp, RepeatRangeOp
from tests.test_grid_transformer import create_mock_grid


def test_parse_cut_and_repeat():
    grid = create_mock_grid(num_bars=8, bpm=120.0)
    op, err, special = parse_natural_language_command("Cut beat 1-32 and repeat it twice.", grid)
    assert op is not None
    assert isinstance(op, RepeatRangeOp)
    assert op.start_beat == 1
    assert op.end_beat == 32
    assert op.times == 2


def test_parse_fade_out():
    grid = create_mock_grid(num_bars=8, bpm=120.0)
    op, err, special = parse_natural_language_command("Now fade out the last 8 beats.", grid)
    assert op is not None
    assert isinstance(op, FadeOp)
    assert op.fade_type == "out"
    assert op.end_beat == 32
    assert op.start_beat == 25


def test_parse_remove_bar():
    grid = create_mock_grid(num_bars=8, bpm=120.0)
    op, err, special = parse_natural_language_command("Remove bar 5.", grid)
    assert op is not None
    assert isinstance(op, RemoveRangeOp)
    assert op.start_bar == 5
    assert op.end_bar == 5


def test_parse_loop_first_4_bars():
    grid = create_mock_grid(num_bars=8, bpm=120.0)
    op, err, special = parse_natural_language_command("Loop the first 4 bars four times, then let the track play on.", grid)
    assert op is not None
    assert isinstance(op, RepeatRangeOp)
    assert op.start_bar == 1
    assert op.end_bar == 4
    assert op.times == 4


def test_parse_pushback_subjective():
    grid = create_mock_grid(num_bars=8, bpm=120.0)
    op, err, special = parse_natural_language_command("Chop out the boring part.", grid)
    assert op is None
    assert err is not None
    assert "boring" in err.lower()


def test_parse_undo_redo():
    grid = create_mock_grid(num_bars=8, bpm=120.0)
    op, err, special = parse_natural_language_command("Undo", grid)
    assert special == "UNDO"

    op, err, special = parse_natural_language_command("Redo", grid)
    assert special == "REDO"


def test_echo_statement_format():
    grid = create_mock_grid(num_bars=8, bpm=120.0)
    op = RepeatRangeOp(start_beat=1, end_beat=32, times=2)
    echo = generate_echo_statement(op, grid)
    assert echo.start_beat == 1
    assert echo.end_beat == 32
    assert echo.start_time_seconds == 0.0
    assert echo.duration_seconds > 0.0
    assert "Repeating beats 1–32" in echo.summary
