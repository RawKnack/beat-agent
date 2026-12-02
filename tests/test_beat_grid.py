import numpy as np
import pytest

from app.analysis.grid_builder import build_beat_grid, DEFAULT_TIME_SIGNATURE
from app.schemas.beat_grid import BeatGrid, GridType


def _make_beat_times(bpm: float, duration_s: float) -> np.ndarray:
    beat_period = 60.0 / bpm
    return np.arange(0, duration_s, beat_period)


def test_build_beat_grid_returns_beat_grid_instance():
    times = _make_beat_times(120.0, 10.0)
    grid = build_beat_grid("track-01", 10.0, 120.0, times, 0.85)
    assert isinstance(grid, BeatGrid)


def test_beat_grid_beat_count_matches_times():
    times = _make_beat_times(120.0, 10.0)
    grid = build_beat_grid("track-01", 10.0, 120.0, times, 0.85)
    assert len(grid.beats) == len(times)


def test_beat_index_is_one_based():
    times = _make_beat_times(120.0, 8.0)
    grid = build_beat_grid("track-01", 8.0, 120.0, times, 0.7)
    assert grid.beats[0].beat_index == 1
    assert grid.beats[1].beat_index == 2


def test_bar_numbers_are_one_based():
    times = _make_beat_times(120.0, 8.0)
    grid = build_beat_grid("track-01", 8.0, 120.0, times, 0.7)
    assert grid.beats[0].bar_number == 1


def test_position_in_bar_cycles_correctly():
    times = _make_beat_times(120.0, 8.0)
    grid = build_beat_grid("track-01", 8.0, 120.0, times, 0.7)
    positions = [b.position_in_bar for b in grid.beats[:8]]
    assert positions == [1, 2, 3, 4, 1, 2, 3, 4]


def test_bar_number_increments_every_four_beats():
    times = _make_beat_times(120.0, 10.0)
    grid = build_beat_grid("track-01", 10.0, 120.0, times, 0.7)
    for i, beat in enumerate(grid.beats):
        expected_bar = (i // 4) + 1
        assert beat.bar_number == expected_bar, (
            f"Beat {i}: expected bar {expected_bar}, got {beat.bar_number}"
        )


def test_downbeat_times_are_at_position_one():
    times = _make_beat_times(120.0, 10.0)
    grid = build_beat_grid("track-01", 10.0, 120.0, times, 0.7)
    expected_downbeats = {b.timestamp for b in grid.beats if b.position_in_bar == 1}
    actual_downbeats = set(grid.downbeat_times)
    assert actual_downbeats == expected_downbeats


def test_grid_type_is_constant():
    times = _make_beat_times(120.0, 10.0)
    grid = build_beat_grid("track-01", 10.0, 120.0, times, 0.7)
    assert grid.grid_type == GridType.CONSTANT


def test_empty_beat_times_produces_empty_grid():
    grid = build_beat_grid("track-empty", 5.0, 0.0, np.array([]), 0.0)
    assert grid.beats == []
    assert grid.downbeat_times == []
    assert grid.tempo == 0.0


def test_beat_grid_serializes_to_dict():
    times = _make_beat_times(120.0, 8.0)
    grid = build_beat_grid("track-01", 8.0, 120.0, times, 0.85)
    data = grid.model_dump()

    assert data["track_id"] == "track-01"
    assert isinstance(data["beats"], list)
    assert isinstance(data["beats"][0]["timestamp"], float)
    assert data["beat_index_convention"] == "one-based"
    assert data["bar_number_convention"] == "one-based"


def test_beat_grid_round_trips_via_json():
    times = _make_beat_times(90.0, 10.0)
    grid = build_beat_grid("track-rt", 10.0, 90.0, times, 0.6)
    json_str = grid.model_dump_json()
    restored = BeatGrid.model_validate_json(json_str)

    assert restored.track_id == grid.track_id
    assert len(restored.beats) == len(grid.beats)
    assert restored.beats[0].timestamp == pytest.approx(grid.beats[0].timestamp)


def test_confidence_stored_correctly():
    times = _make_beat_times(120.0, 8.0)
    grid = build_beat_grid("track-01", 8.0, 120.0, times, 0.73)
    assert grid.confidence == pytest.approx(0.73)


def test_tracker_field_is_librosa_baseline():
    times = _make_beat_times(120.0, 8.0)
    grid = build_beat_grid("track-01", 8.0, 120.0, times, 0.5)
    assert grid.tracker == "librosa-baseline"
