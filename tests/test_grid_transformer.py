import pytest

from app.analysis.edl.grid_transformer import (
    resolve_musical_bounds,
    transform_grid_keep_only,
    transform_grid_remove,
    transform_grid_repeat,
)
from app.schemas.beat_grid import Beat, BeatGrid, GridType, TimeSignature


def create_mock_grid(num_bars: int = 4, beats_per_bar: int = 4, bpm: float = 120.0) -> BeatGrid:
    spb = 60.0 / bpm
    beats = []
    idx = 1
    for bar in range(1, num_bars + 1):
        for pos in range(1, beats_per_bar + 1):
            time = (idx - 1) * spb
            beats.append(
                Beat(
                    timestamp=round(time, 4),
                    beat_index=idx,
                    bar_number=bar,
                    position_in_bar=pos,
                    is_downbeat=(pos == 1),
                    confidence=0.95,
                )
            )
            idx += 1

    dur = idx * spb
    downbeats = [b.timestamp for b in beats if b.is_downbeat]
    return BeatGrid(
        track_id="mock_track",
        duration=round(dur, 4),
        tempo=bpm,
        confidence=0.95,
        time_signature=TimeSignature(numerator=beats_per_bar, denominator=4),
        grid_type=GridType.CONSTANT,
        beats=beats,
        downbeat_times=downbeats,
    )


def test_resolve_musical_bounds_bar():
    grid = create_mock_grid(num_bars=8, bpm=120.0)
    s_sec, e_sec, s_b, e_b, s_bar, e_bar = resolve_musical_bounds(grid, start_bar=2, end_bar=2)
    assert s_b == 5
    assert s_sec == pytest.approx(2.0, abs=0.01)
    assert e_sec == pytest.approx(4.0, abs=0.01)
    assert s_bar == 2
    assert e_bar == 2


def test_resolve_musical_bounds_beats():
    grid = create_mock_grid(num_bars=8, bpm=120.0)
    s_sec, e_sec, s_b, e_b, s_bar, e_bar = resolve_musical_bounds(grid, start_beat=1, end_beat=8)
    assert s_b == 1
    assert e_b == 8
    assert s_sec == pytest.approx(0.0, abs=0.01)
    assert e_sec == pytest.approx(4.0, abs=0.01)


def test_transform_grid_remove():
    grid = create_mock_grid(num_bars=4, bpm=120.0)
    initial_dur = grid.duration
    transformed = transform_grid_remove(grid, start_sec=2.0, end_sec=4.0, new_duration=initial_dur - 2.0)
    assert len(transformed.beats) == 12
    assert transformed.beats[0].timestamp == 0.0
    assert transformed.beats[-1].timestamp < transformed.duration


def test_transform_grid_repeat():
    grid = create_mock_grid(num_bars=4, bpm=120.0)
    transformed = transform_grid_repeat(grid, start_sec=0.0, end_sec=2.0, times=1, new_duration=grid.duration + 2.0)
    assert len(transformed.beats) == len(grid.beats) + 4
    assert transformed.duration == grid.duration + 2.0


def test_transform_grid_keep_only():
    grid = create_mock_grid(num_bars=4, bpm=120.0)
    transformed = transform_grid_keep_only(grid, start_sec=2.0, end_sec=4.0, new_duration=2.0)
    assert len(transformed.beats) == 4
    assert transformed.beats[0].timestamp == 0.0
    assert transformed.duration == 2.0
