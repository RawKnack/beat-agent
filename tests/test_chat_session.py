import io
import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from app.analysis.edl.session_manager import session_manager
from app.main import app
from app.services.chat_edit_service import execute_chat_message
from tests.test_grid_transformer import create_mock_grid

client = TestClient(app)


def test_session_lifecycle_and_undo_redo():
    sr = 44100
    audio = np.zeros(sr * 16, dtype=np.float32)
    grid = create_mock_grid(num_bars=8, bpm=120.0)

    session = session_manager.create_session(
        initial_audio=audio,
        initial_grid=grid,
        sample_rate=sr,
        channels=1,
        original_filename="test_track.wav",
    )
    sid = session.session_id

    res1 = execute_chat_message(sid, "Remove bar 5")
    assert res1.applied is True
    assert res1.can_undo is True
    assert res1.can_redo is False

    res2 = execute_chat_message(sid, "Now fade out the last 8 beats")
    assert res2.applied is True
    assert res2.can_undo is True

    res3 = execute_chat_message(sid, "Undo")
    assert res3.applied is True
    assert res3.can_undo is True
    assert res3.can_redo is True

    res4 = execute_chat_message(sid, "Redo")
    assert res4.applied is True

    res5 = execute_chat_message(sid, "Chop out the boring part")
    assert res5.applied is False
    assert res5.pushed_back is True


def test_chat_api_endpoints():
    sr = 22050
    dur = 4.0
    audio_data = (np.sin(2 * np.pi * 440.0 * np.linspace(0, dur, int(sr * dur))) * 0.5).astype(np.float32)

    buf = io.BytesIO()
    sf.write(buf, audio_data, sr, format="WAV", subtype="PCM_16")
    buf.seek(0)

    init_resp = client.post(
        "/api/v1/chat/init?tracker=librosa",
        files={"file": ("test_sine.wav", buf.read(), "audio/wav")},
    )
    assert init_resp.status_code == 201
    init_data = init_resp.json()
    sid = init_data["session_id"]

    edit_resp = client.post(
        "/api/v1/chat/edit",
        json={"session_id": sid, "message": "Remove bar 1"},
    )
    assert edit_resp.status_code == 200
    edit_data = edit_resp.json()
    assert edit_data["applied"] is True
    assert edit_data["can_undo"] is True

    undo_resp = client.post(f"/api/v1/chat/undo?session_id={sid}")
    assert undo_resp.status_code == 200
    assert undo_resp.json()["applied"] is True

    audio_resp = client.get(f"/api/v1/chat/audio/{sid}")
    assert audio_resp.status_code == 200
    assert audio_resp.headers["content-type"] == "audio/wav"

    state_resp = client.get(f"/api/v1/chat/session/{sid}")
    assert state_resp.status_code == 200
    assert state_resp.json()["session_id"] == sid
