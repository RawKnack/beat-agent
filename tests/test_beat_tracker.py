import numpy as np
import pytest

from app.analysis.beat_tracker import track_beats, MINIMUM_BEATS_FOR_VALID_RESULT


SR = 22050


def _silence(duration_s: float = 5.0) -> np.ndarray:
    return np.zeros(int(SR * duration_s), dtype=np.float32)


def _synthetic_beat_signal(bpm: float, duration_s: float = 10.0) -> np.ndarray:
    """
    Generates a synthetic click track at the given BPM.
    Each beat is a short Gaussian pulse at the correct onset time.
    Librosa's beat tracker can reliably detect these.
    """
    num_samples = int(SR * duration_s)
    audio = np.zeros(num_samples, dtype=np.float32)
    beat_period_s = 60.0 / bpm
    beat_times = np.arange(0, duration_s, beat_period_s)

    pulse_width = int(SR * 0.005)
    for t in beat_times:
        center = int(t * SR)
        start = max(0, center - pulse_width)
        end = min(num_samples, center + pulse_width)
        window = np.hanning(end - start)
        audio[start:end] += window.astype(np.float32)

    peak = np.max(np.abs(audio))
    if peak > 0:
        audio = audio / peak
    return audio


def test_track_beats_silent_returns_empty():
    result = track_beats(_silence(), SR)

    assert result.bpm == 0.0
    assert len(result.beat_times) == 0
    assert len(result.beat_frames) == 0
    assert result.confidence == 0.0


def test_track_beats_returns_bpm(monkeypatch):
    audio = _synthetic_beat_signal(bpm=120.0, duration_s=10.0)
    result = track_beats(audio, SR)

    assert result.bpm > 0.0
    assert isinstance(result.bpm, float)


def test_track_beats_returns_sorted_timestamps():
    audio = _synthetic_beat_signal(bpm=120.0, duration_s=10.0)
    result = track_beats(audio, SR)

    assert len(result.beat_times) >= MINIMUM_BEATS_FOR_VALID_RESULT
    assert np.all(np.diff(result.beat_times) > 0), "Beat times must be strictly increasing"


def test_track_beats_timestamps_within_duration():
    duration_s = 10.0
    audio = _synthetic_beat_signal(bpm=120.0, duration_s=duration_s)
    result = track_beats(audio, SR)

    assert np.all(result.beat_times >= 0.0)
    assert np.all(result.beat_times <= duration_s)


def test_track_beats_confidence_in_range():
    audio = _synthetic_beat_signal(bpm=120.0, duration_s=10.0)
    result = track_beats(audio, SR)

    assert 0.0 <= result.confidence <= 1.0


def test_track_beats_silent_confidence_is_zero():
    result = track_beats(_silence(), SR)
    assert result.confidence == 0.0


def test_beat_frames_and_times_same_length():
    audio = _synthetic_beat_signal(bpm=120.0, duration_s=10.0)
    result = track_beats(audio, SR)

    assert len(result.beat_times) == len(result.beat_frames)


def test_tracker_identifier_is_set():
    audio = _synthetic_beat_signal(bpm=120.0, duration_s=10.0)
    result = track_beats(audio, SR, tracker_name="librosa")
    assert result.tracker == "librosa-baseline"
