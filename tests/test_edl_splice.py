import numpy as np
import pytest

from app.analysis.edl.splice_engine import (
    apply_fade_audio,
    apply_gain_audio,
    apply_micro_fade,
    crossfade_segments,
    find_nearest_zero_crossing,
    insert_range_audio,
    keep_only_range_audio,
    remove_range_audio,
    repeat_range_audio,
)


def generate_sine_wave(freq: float = 440.0, dur: float = 2.0, sr: int = 44100) -> np.ndarray:
    t = np.linspace(0, dur, int(sr * dur), endpoint=False)
    return (np.sin(2 * np.pi * freq * t) * 0.8).astype(np.float32)


def test_find_nearest_zero_crossing():
    sr = 44100
    audio = generate_sine_wave(freq=100.0, dur=1.0, sr=sr)
    target_idx = int(sr * 0.1)
    found_idx = find_nearest_zero_crossing(audio, target_idx, window=256)
    assert abs(audio[found_idx]) < 0.1


def test_crossfade_segments():
    sr = 44100
    seg_a = np.ones((1, sr), dtype=np.float32)
    seg_b = np.ones((1, sr), dtype=np.float32) * 2.0
    merged = crossfade_segments(seg_a, seg_b, sr, crossfade_ms=10.0)
    assert merged.ndim == 2
    assert merged.shape[1] > sr


def test_remove_range_audio():
    sr = 44100
    audio = generate_sine_wave(freq=200.0, dur=4.0, sr=sr)
    cut = remove_range_audio(audio, sr, start_sec=1.0, end_sec=2.0)
    expected_dur = 3.0
    actual_dur = len(cut) / sr
    assert abs(actual_dur - expected_dur) < 0.05


def test_keep_only_range_audio():
    sr = 44100
    audio = generate_sine_wave(freq=200.0, dur=5.0, sr=sr)
    isolated = keep_only_range_audio(audio, sr, start_sec=1.5, end_sec=3.5)
    expected_dur = 2.0
    actual_dur = len(isolated) / sr
    assert abs(actual_dur - expected_dur) < 0.05


def test_repeat_range_audio():
    sr = 44100
    audio = generate_sine_wave(freq=200.0, dur=3.0, sr=sr)
    repeated = repeat_range_audio(audio, sr, start_sec=1.0, end_sec=2.0, times=2)
    expected_dur = 5.0
    actual_dur = len(repeated) / sr
    assert abs(actual_dur - expected_dur) < 0.1


def test_insert_range_audio():
    sr = 44100
    audio = generate_sine_wave(freq=200.0, dur=3.0, sr=sr)
    inserted = insert_range_audio(audio, sr, source_start_sec=0.0, source_end_sec=1.0, target_sec=2.0)
    expected_dur = 4.0
    actual_dur = len(inserted) / sr
    assert abs(actual_dur - expected_dur) < 0.1


def test_apply_fade_audio():
    sr = 44100
    audio = np.ones(sr * 2, dtype=np.float32)
    faded_out = apply_fade_audio(audio, sr, start_sec=1.0, end_sec=2.0, fade_type="out")
    assert faded_out[0] == pytest.approx(1.0, abs=1e-3)
    assert faded_out[-1] == pytest.approx(0.0, abs=1e-3)

    faded_in = apply_fade_audio(audio, sr, start_sec=0.0, end_sec=1.0, fade_type="in")
    assert faded_in[0] == pytest.approx(0.0, abs=1e-3)
    assert faded_in[int(sr * 1.5)] == pytest.approx(1.0, abs=1e-3)


def test_apply_gain_audio():
    sr = 44100
    audio = np.ones(sr * 2, dtype=np.float32)
    boosted = apply_gain_audio(audio, sr, start_sec=0.5, end_sec=1.5, gain_db=6.0)
    mid_idx = int(sr * 1.0)
    assert boosted[mid_idx] == pytest.approx(1.995, abs=0.1)


def test_stereo_splice():
    sr = 44100
    stereo = np.ones((2, sr * 3), dtype=np.float32)
    cut = remove_range_audio(stereo, sr, start_sec=1.0, end_sec=2.0)
    assert cut.ndim == 2
    assert cut.shape[0] == 2
    assert abs(cut.shape[1] / sr - 2.0) < 0.05
