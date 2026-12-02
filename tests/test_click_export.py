import numpy as np
import pytest

from app.analysis.click_export import generate_click_track


SR = 22050


def _mono_noise(duration_s: float = 2.0) -> np.ndarray:
    rng = np.random.default_rng(0)
    return (rng.standard_normal(int(SR * duration_s)) * 0.3).astype(np.float32)


def _beat_times(bpm: float, duration_s: float) -> np.ndarray:
    beat_period = 60.0 / bpm
    return np.arange(0, duration_s, beat_period)


def test_output_length_matches_input():
    audio = _mono_noise(3.0)
    beats = _beat_times(120.0, 3.0)
    result = generate_click_track(audio, SR, beats, [beats[0]])
    assert len(result) == len(audio)


def test_output_differs_from_input_when_beats_present():
    audio = _mono_noise(3.0)
    beats = _beat_times(120.0, 3.0)
    result = generate_click_track(audio, SR, beats, [])
    assert not np.array_equal(result, audio), "Click track should differ from original"


def test_output_stays_within_clip_range():
    audio = _mono_noise(3.0)
    beats = _beat_times(120.0, 3.0)
    result = generate_click_track(audio, SR, beats, list(beats[:4]))
    assert np.all(result >= -1.0) and np.all(result <= 1.0)


def test_empty_beats_returns_original_unchanged():
    audio = _mono_noise(3.0)
    result = generate_click_track(audio, SR, np.array([]), [])
    assert np.array_equal(result, audio)


def test_stereo_input_raises():
    stereo = np.zeros((2, SR), dtype=np.float32)
    with pytest.raises(ValueError, match="1-D mono"):
        generate_click_track(stereo, SR, np.array([0.5]), [])


def test_downbeat_clicks_add_energy_at_downbeat_positions():
    audio = np.zeros(SR * 5, dtype=np.float32)
    beats = _beat_times(120.0, 5.0)
    downbeats = [beats[0], beats[4], beats[8]]

    without_downbeats = generate_click_track(audio, SR, beats, [])
    with_downbeats = generate_click_track(audio, SR, beats, downbeats)

    downbeat_sample = int(beats[0] * SR)
    region = slice(max(0, downbeat_sample - 50), min(len(audio), downbeat_sample + 500))
    assert np.sum(np.abs(with_downbeats[region])) > np.sum(np.abs(without_downbeats[region])), (
        "Downbeat region should have more energy when downbeat clicks are added"
    )


def test_input_audio_is_not_mutated():
    audio = _mono_noise(2.0)
    original_copy = audio.copy()
    beats = _beat_times(120.0, 2.0)
    generate_click_track(audio, SR, beats, [])
    assert np.array_equal(audio, original_copy), "Input array must not be mutated"
