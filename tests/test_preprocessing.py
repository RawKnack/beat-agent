import numpy as np
import pytest

from app.analysis.preprocessing import (
    compute_rms_db,
    normalize_peak,
    preprocess_for_analysis,
    to_mono,
    validate_duration,
)


SR = 22050


def _silence(length: int) -> np.ndarray:
    return np.zeros(length, dtype=np.float32)


def _noise(length: int, amplitude: float = 0.5) -> np.ndarray:
    rng = np.random.default_rng(42)
    return (rng.standard_normal(length) * amplitude).astype(np.float32)


def test_to_mono_1d_passthrough():
    audio = _noise(SR)
    result = to_mono(audio)
    assert result.ndim == 1
    assert np.array_equal(result, audio)


def test_to_mono_stereo_reduces_to_1d():
    stereo = np.stack([_noise(SR, 0.8), _noise(SR, 0.3)])
    result = to_mono(stereo)
    assert result.ndim == 1
    assert len(result) == SR


def test_normalize_peak_scales_to_one():
    audio = _noise(SR, amplitude=0.1)
    result = normalize_peak(audio)
    assert np.max(np.abs(result)) == pytest.approx(1.0, abs=1e-6)


def test_normalize_peak_silent_passthrough():
    silent = _silence(SR)
    result = normalize_peak(silent)
    assert np.all(result == 0.0)


def test_compute_rms_db_known_signal():
    sr = 1000
    t = np.linspace(0, 1, sr, endpoint=False, dtype=np.float32)
    sine = np.sin(2 * np.pi * 440 * t)
    rms_db = compute_rms_db(sine)
    expected = 20 * np.log10(1.0 / np.sqrt(2))
    assert rms_db == pytest.approx(expected, abs=0.1)


def test_compute_rms_db_silence_returns_floor():
    rms_db = compute_rms_db(_silence(SR))
    assert rms_db <= -100.0


def test_validate_duration_raises_on_too_short():
    short = _noise(100)
    with pytest.raises(ValueError, match="below the minimum"):
        validate_duration(short, SR)


def test_validate_duration_passes_on_sufficient():
    audio = _noise(SR)
    validate_duration(audio, SR)


def test_preprocess_returns_normalized_audio():
    audio = _noise(SR, amplitude=0.05)
    result = preprocess_for_analysis(audio, SR)
    assert np.max(np.abs(result.audio)) == pytest.approx(1.0, abs=1e-5)


def test_preprocess_silent_flags_is_silent():
    audio = _silence(SR)
    result = preprocess_for_analysis(audio, SR)
    assert result.is_silent is True


def test_preprocess_normal_audio_not_silent():
    audio = _noise(SR, amplitude=0.5)
    result = preprocess_for_analysis(audio, SR)
    assert not result.is_silent


def test_preprocess_with_target_sr_resamples():
    audio = _noise(SR)
    target = 16000
    result = preprocess_for_analysis(audio, SR, target_sr=target)
    assert result.sample_rate == target
    expected_length = int(len(audio) * target / SR)
    assert abs(len(result.audio) - expected_length) <= 2


def test_preprocess_duration_matches_sample_count():
    audio = _noise(SR * 3)
    result = preprocess_for_analysis(audio, SR)
    assert result.duration == pytest.approx(len(result.audio) / result.sample_rate, abs=1e-4)
