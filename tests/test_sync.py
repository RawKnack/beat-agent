import io
from pathlib import Path
import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from app.analysis.grid_builder import build_beat_grid
from app.analysis.sync.engine import compute_synchronization
from app.analysis.sync.renderer import (
    align_audio_arrays,
    apply_pitch_preserved_stretch,
    render_synchronized_audio,
)
from app.main import app
from app.schemas.sync import SyncResult, SyncStatus

client = TestClient(app)


def _make_grid(track_id: str, bpm: float, duration_s: float, offset_s: float = 0.0) -> any:
    period = 60.0 / bpm
    times = np.arange(offset_s, duration_s, period)
    valid_times = times[times >= 0.0]
    downbeats = valid_times[::4]
    return build_beat_grid(
        track_id=track_id,
        duration=duration_s,
        bpm=bpm,
        beat_times=valid_times,
        confidence=0.95,
        downbeat_times=downbeats,
    )


def _make_wav_bytes(bpm: float = 120.0, duration_s: float = 4.0, sr: int = 22050) -> bytes:
    period = 60.0 / bpm
    audio = np.zeros(int(sr * duration_s), dtype=np.float32)
    for bt in np.arange(0, duration_s, period):
        idx = int(bt * sr)
        audio[max(0, idx - 50): min(len(audio), idx + 50)] = 0.8
    buf = io.BytesIO()
    sf.write(buf, audio, sr, format="WAV")
    buf.seek(0)
    return buf.read()


def test_sync_identical_bpm_aligned():
    grid_a = _make_grid("track_a", 120.0, 8.0, 0.0)
    grid_b = _make_grid("track_b", 120.0, 8.0, 0.0)

    res = compute_synchronization(grid_a, grid_b)

    assert res.status == SyncStatus.SYNCHRONIZED
    assert res.applied_stretch_ratio == pytest.approx(1.0, abs=1e-4)
    assert res.applied_offset_seconds == pytest.approx(0.0, abs=1e-4)
    assert res.metrics.mean_absolute_error_ms <= 1.0
    assert res.metrics.median_error_ms <= 1.0
    assert len(res.beat_correspondences) > 0


def test_sync_identical_bpm_with_offset():
    grid_a = _make_grid("track_a", 120.0, 8.0, 0.0)
    grid_b = _make_grid("track_b", 120.0, 8.0, 0.35)

    res = compute_synchronization(grid_a, grid_b)

    assert res.status == SyncStatus.SYNCHRONIZED
    assert res.applied_stretch_ratio == pytest.approx(1.0, abs=1e-4)
    assert res.applied_offset_seconds == pytest.approx(-0.35, abs=0.05)
    assert res.metrics.mean_absolute_error_ms <= 5.0
    assert res.metrics.median_error_ms <= 5.0


def test_sync_different_bpm():
    grid_a = _make_grid("track_a", 128.0, 8.0, 0.0)
    grid_b = _make_grid("track_b", 120.0, 8.0, 0.0)

    res = compute_synchronization(grid_a, grid_b)

    expected_ratio = 128.0 / 120.0
    assert res.status == SyncStatus.SYNCHRONIZED
    assert res.applied_stretch_ratio == pytest.approx(expected_ratio, abs=1e-3)
    assert res.metrics.mean_absolute_error_ms <= 5.0


def test_sync_downbeat_anchor_selection():
    grid_a = _make_grid("track_a", 120.0, 10.0, 0.0)
    grid_b = _make_grid("track_b", 120.0, 6.0, 0.0)

    res = compute_synchronization(grid_a, grid_b, anchor_bar_a=3, anchor_bar_b=1)

    assert res.downbeat_alignment is not None
    assert res.downbeat_alignment.anchor_bar_a == 3
    assert res.downbeat_alignment.anchor_bar_b == 1
    assert res.applied_offset_seconds == pytest.approx(4.0, abs=0.05)


def test_sync_insufficient_data():
    empty_grid = build_beat_grid("empty", 5.0, 0.0, np.array([]), 0.0)
    normal_grid = _make_grid("normal", 120.0, 5.0)

    res = compute_synchronization(empty_grid, normal_grid)
    assert res.status == SyncStatus.INSUFFICIENT_DATA
    assert res.confidence == 0.0


def test_sync_incompatible_rhythm():
    grid_a = _make_grid("track_a", 140.0, 6.0)
    grid_b = _make_grid("track_b", 50.0, 6.0)

    res = compute_synchronization(grid_a, grid_b)
    assert res.status == SyncStatus.INCOMPATIBLE_RHYTHM


def test_pitch_preserved_stretch():
    sr = 22050
    audio = np.sin(2 * np.pi * 440 * np.linspace(0, 1.0, sr, endpoint=False)).astype(np.float32)
    stretched = apply_pitch_preserved_stretch(audio, stretch_ratio=1.2)

    expected_len = int(len(audio) / 1.2)
    assert abs(len(stretched) - expected_len) <= int(0.05 * expected_len)


def test_align_audio_arrays_positive_offset():
    sr = 1000
    a = np.ones(sr, dtype=np.float32)
    b = np.ones(sr, dtype=np.float32)

    aligned_a, aligned_b = align_audio_arrays(a, b, offset_seconds=0.2, sample_rate=sr)

    assert len(aligned_a) == len(aligned_b)
    assert np.all(aligned_b[:200] == 0.0)
    assert np.all(aligned_b[200:1200] == 1.0)


def test_render_synchronized_audio_prevents_clipping(tmp_path):
    sr = 22050
    audio_a = np.ones(sr * 2, dtype=np.float32) * 0.9
    audio_b = np.ones(sr * 2, dtype=np.float32) * 0.9

    output = render_synchronized_audio(
        audio_a=audio_a,
        audio_b=audio_b,
        sample_rate=sr,
        stretch_ratio=1.0,
        offset_seconds=0.0,
        sync_id="test_clip",
    )

    assert output.exists()
    data, read_sr = sf.read(str(output))
    assert read_sr == sr
    assert np.max(np.abs(data)) <= 0.96


def test_api_synchronize_endpoint():
    wav_a = _make_wav_bytes(bpm=128.0, duration_s=4.0)
    wav_b = _make_wav_bytes(bpm=120.0, duration_s=4.0)

    response = client.post(
        "/api/v1/audio/synchronize",
        files={
            "file_a": ("master.wav", wav_a, "audio/wav"),
            "file_b": ("slave.wav", wav_b, "audio/wav"),
        },
    )

    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    sync_res = data["sync_result"]
    assert "track_a_id" in sync_res
    assert "track_b_id" in sync_res
    assert "tempo_ratio" in sync_res
    assert "status" in sync_res
    assert "metrics" in sync_res
    assert sync_res["preview_audio_path"] is not None
    assert sync_res["preview_audio_url"] is not None
    assert sync_res["preview_audio_url"].startswith("/api/v1/audio/sync-preview/")

    preview_resp = client.get(sync_res["preview_audio_url"])
    assert preview_resp.status_code == 200
    assert "audio/wav" in preview_resp.headers["content-type"]
    assert len(preview_resp.content) > 44


def test_api_sync_preview_invalid_and_missing():
    bad_resp = client.get("/api/v1/audio/sync-preview/bad..id")
    assert bad_resp.status_code == 400

    missing_resp = client.get("/api/v1/audio/sync-preview/nonexistent-sync-id")
    assert missing_resp.status_code == 404


def test_frontend_has_two_track_merge_ui():
    resp = client.get("/")
    assert resp.status_code == 200
    assert "Two-Track Beat-Match" in resp.text
    assert "/api/v1/audio/synchronize" in resp.text


def test_api_synchronize_invalid_format():
    wav_a = _make_wav_bytes(bpm=120.0, duration_s=2.0)
    response = client.post(
        "/api/v1/audio/synchronize",
        files={
            "file_a": ("master.wav", wav_a, "audio/wav"),
            "file_b": ("slave.txt", b"not audio", "text/plain"),
        },
    )
    assert response.status_code == 415
