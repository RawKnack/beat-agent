import io
import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def _create_wav_bytes(sr: int = 22050, duration: float = 3.0, freq: float = 440.0) -> bytes:
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    # create beat pulse signal
    audio = np.sin(2 * np.pi * freq * t).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, audio, sr, format="WAV")
    buf.seek(0)
    return buf.read()


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert "version" in data


def test_analyze_valid_wav():
    wav_bytes = _create_wav_bytes(sr=22050, duration=4.0)
    response = client.post(
        "/api/v1/audio/analyze",
        files={"file": ("test.wav", wav_bytes, "audio/wav")},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert "track_id" in data
    assert "metadata" in data
    assert data["metadata"]["format"] == "WAV"
    assert data["metadata"]["sample_rate"] == 22050
    assert "beat_grid" in data
    assert data["beat_grid"]["beat_index_convention"] == "one-based"
    assert data["beat_grid"]["bar_number_convention"] == "one-based"
    assert data["beat_grid"]["grid_type"] == "constant"


def test_analyze_unsupported_format():
    response = client.post(
        "/api/v1/audio/analyze",
        files={"file": ("test.xyz", b"fake binary data", "application/octet-stream")},
    )
    assert response.status_code == 415
    assert "Unsupported file extension" in response.json()["detail"]


def test_analyze_empty_file():
    response = client.post(
        "/api/v1/audio/analyze",
        files={"file": ("empty.wav", b"", "audio/wav")},
    )
    assert response.status_code == 422
    assert "empty" in response.json()["detail"].lower()


def test_analyze_corrupted_file():
    response = client.post(
        "/api/v1/audio/analyze",
        files={"file": ("corrupt.wav", b"not-a-valid-wav-header", "audio/wav")},
    )
    assert response.status_code in (422, 500)
