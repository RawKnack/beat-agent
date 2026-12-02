import io
import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from app.analysis.grid_builder import (
    assign_bars_and_positions,
    build_beat_grid,
    calculate_local_tempos,
    classify_grid_type,
    infer_time_signature_from_downbeats,
    match_downbeats_to_beats,
)
from app.analysis.trackers.base import TrackerOutput
from app.analysis.trackers.beat_this_tracker import BeatThisTracker
from app.analysis.trackers.factory import get_tracker, list_available_trackers
from app.analysis.trackers.librosa_tracker import LibrosaBaselineTracker
from app.main import app
from app.schemas.beat_grid import BeatGrid, GridType, TimeSignature
from evals.run_evals import compute_metrics

client = TestClient(app)


def test_tracker_factory_selection():
    tracker_librosa = get_tracker("librosa")
    assert isinstance(tracker_librosa, LibrosaBaselineTracker)
    assert tracker_librosa.name == "librosa-baseline"

    tracker_beat_this = get_tracker("beat_this")
    assert isinstance(tracker_beat_this, BeatThisTracker)
    assert tracker_beat_this.name == "beat_this"

    available = list_available_trackers()
    assert "beat_this" in available
    assert "librosa" in available

    with pytest.raises(ValueError, match="Unknown tracker"):
        get_tracker("non_existent_tracker")


def test_variable_tempo_calculation():
    intervals = [0.60, 0.58, 0.55, 0.50, 0.46, 0.42, 0.38]
    times = [0.0]
    for dt in intervals:
        times.append(times[-1] + dt)
    beat_times = np.array(times, dtype=np.float64)

    local_tempos = calculate_local_tempos(beat_times)
    assert len(local_tempos) == len(intervals)
    assert local_tempos[0].local_bpm == pytest.approx(60.0 / 0.60, abs=0.1)
    assert local_tempos[-1].local_bpm == pytest.approx(60.0 / 0.38, abs=0.1)

    grid_type, std_bpm = classify_grid_type(local_tempos, threshold_bpm=3.5)
    assert grid_type == GridType.VARIABLE
    assert std_bpm > 3.5


def test_constant_tempo_classification():
    beat_period = 0.5
    beat_times = np.arange(0, 10.0, beat_period)
    local_tempos = calculate_local_tempos(beat_times)
    grid_type, std_bpm = classify_grid_type(local_tempos, threshold_bpm=3.5)

    assert grid_type == GridType.CONSTANT
    assert std_bpm == pytest.approx(0.0, abs=1e-3)


def test_tempo_transition():
    first_part = np.arange(0, 5.0, 0.60)
    second_part = np.arange(5.0, 10.0, 0.40)
    beat_times = np.concatenate([first_part, second_part])

    local_tempos = calculate_local_tempos(beat_times)
    grid_type, std_bpm = classify_grid_type(local_tempos, threshold_bpm=3.5)

    assert grid_type == GridType.VARIABLE
    assert std_bpm > 10.0


def test_genuine_downbeat_matching():
    beat_times = np.array([0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0])
    downbeat_times = np.array([0.51, 2.49])

    matched = match_downbeats_to_beats(beat_times, downbeat_times, max_tolerance_s=0.05)
    assert matched == {0, 4}

    beats, time_sig = assign_bars_and_positions(beat_times, matched)
    assert len(beats) == 8
    assert beats[0].is_downbeat is True
    assert beats[0].bar_number == 1
    assert beats[0].position_in_bar == 1

    assert beats[1].is_downbeat is False
    assert beats[1].bar_number == 1
    assert beats[1].position_in_bar == 2

    assert beats[4].is_downbeat is True
    assert beats[4].bar_number == 2
    assert beats[4].position_in_bar == 1


def test_downbeat_pickup_bar_handling():
    beat_times = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5])
    downbeat_times = np.array([1.0])

    matched = match_downbeats_to_beats(beat_times, downbeat_times)
    assert matched == {2}

    beats, _ = assign_bars_and_positions(beat_times, matched)
    assert beats[0].bar_number == 0
    assert beats[0].is_downbeat is False
    assert beats[1].bar_number == 0
    assert beats[1].is_downbeat is False
    assert beats[2].bar_number == 1
    assert beats[2].is_downbeat is True
    assert beats[2].position_in_bar == 1


def test_time_signature_detection_3_4():
    downbeat_indices = {0, 3, 6, 9, 12}
    time_sig = infer_time_signature_from_downbeats(15, downbeat_indices)
    assert time_sig is not None
    assert time_sig.numerator == 3
    assert time_sig.denominator == 4


def test_time_signature_detection_6_8():
    downbeat_indices = {0, 6, 12, 18}
    time_sig = infer_time_signature_from_downbeats(24, downbeat_indices)
    assert time_sig is not None
    assert time_sig.numerator == 6
    assert time_sig.denominator == 8


def test_weak_and_silent_signals():
    tracker = BeatThisTracker()
    silent_audio = np.zeros(22050 * 3, dtype=np.float32)
    output = tracker.track(silent_audio, 22050)

    assert output.bpm == 0.0
    assert len(output.beat_times) == 0
    assert len(output.downbeat_times) == 0
    assert output.confidence == 0.0


def test_extended_beat_grid_serialization():
    beat_times = np.arange(0, 4.0, 0.5)
    downbeat_times = np.array([0.0, 2.0])

    grid = build_beat_grid(
        track_id="test-p2",
        duration=4.0,
        bpm=120.0,
        beat_times=beat_times,
        confidence=0.92,
        downbeat_times=downbeat_times,
        tracker_name="beat_this",
        tracker_version="1.1.0",
        detection_metadata={"model": "transformer"},
    )

    json_str = grid.model_dump_json()
    restored = BeatGrid.model_validate_json(json_str)

    assert restored.track_id == "test-p2"
    assert restored.tracker == "beat_this"
    assert restored.tracker_version == "1.1.0"
    assert len(restored.local_tempos) == len(beat_times) - 1
    assert restored.detection_metadata["model"] == "transformer"
    assert restored.downbeat_confidence == pytest.approx(0.92)


def test_api_trackers_endpoint():
    response = client.get("/api/v1/audio/trackers")
    assert response.status_code == 200
    data = response.json()
    assert "available_trackers" in data
    assert "beat_this" in data["available_trackers"]
    assert "librosa" in data["available_trackers"]


def test_api_tracker_query_param_selection():
    sr = 22050
    dur = 2.0
    t = np.linspace(0, dur, int(sr * dur), endpoint=False)
    audio = np.sin(2 * np.pi * 440 * t).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, audio, sr, format="WAV")
    buf.seek(0)
    wav_bytes = buf.read()

    res_librosa = client.post(
        "/api/v1/audio/analyze?tracker=librosa",
        files={"file": ("test.wav", wav_bytes, "audio/wav")},
    )
    assert res_librosa.status_code == 200
    assert res_librosa.json()["metadata"]["tracker"] == "librosa-baseline"

    buf.seek(0)
    res_beat_this = client.post(
        "/api/v1/audio/analyze?tracker=beat_this",
        files={"file": ("test.wav", wav_bytes, "audio/wav")},
    )
    assert res_beat_this.status_code == 200
    assert res_beat_this.json()["metadata"]["tracker"] == "beat_this"


def test_evaluation_metrics_precision_recall_fmeasure():
    reference = np.array([0.5, 1.0, 1.5, 2.0])
    perfect_est = np.array([0.5, 1.0, 1.5, 2.0])
    metrics_perfect = compute_metrics(reference, perfect_est, label="beat")
    assert metrics_perfect["beat_f_70ms"] == 1.0
    assert metrics_perfect["beat_f_20ms"] == 1.0

    jittered_est = np.array([0.53, 1.03, 1.53, 2.03])
    metrics_jitter = compute_metrics(reference, jittered_est, label="beat")
    assert metrics_jitter["beat_f_70ms"] == 1.0
    assert metrics_jitter["beat_f_20ms"] == 0.0

    metrics_empty = compute_metrics(reference, np.array([]), label="beat")
    assert metrics_empty["beat_f_70ms"] == 0.0
    assert metrics_empty["beat_f_20ms"] == 0.0
