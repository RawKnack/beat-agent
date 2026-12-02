import json
import numpy as np
import soundfile as sf
import tempfile
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)

sr = 44100
dur = 10.0
bpm = 120.0
beat_period = 60.0 / bpm
audio = np.zeros(int(sr * dur), dtype=np.float32)

beat_times = np.arange(0, dur, beat_period)
for bt in beat_times:
    c = int(bt * sr)
    w = int(sr * 0.004)
    s, e = max(0, c - w), min(len(audio), c + w)
    audio[s:e] += np.hanning(e - s).astype(np.float32)

audio = audio / np.max(np.abs(audio))

with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
    sf.write(f.name, audio, sr)
    fname = f.name

# Test health check
health_res = client.get("/health")
print("Health HTTP:", health_res.status_code, health_res.json())

# Test analyze
with open(fname, "rb") as fh:
    r = client.post(
        "/api/v1/audio/analyze",
        files={"file": ("test_120bpm.wav", fh, "audio/wav")},
    )

data = r.json()
print("Analyze HTTP:", r.status_code)
grid = data["beat_grid"]
print("BPM detected:", grid["tempo"])
print("Beats detected:", len(grid["beats"]))
print("Downbeats:", len(grid["downbeat_times"]))
print("Confidence:", grid["confidence"])
print("Grid type:", grid["grid_type"])
print("Tracker:", grid["tracker"])
print()
print("First 8 beats:")
for b in grid["beats"][:8]:
    print(
        "  beat {:3d} | {:7.3f}s | bar {} pos {}".format(
            b["beat_index"], b["timestamp"], b["bar_number"], b["position_in_bar"]
        )
    )
print()
print("Full beat_grid JSON (sample):")
print(json.dumps(grid, indent=2)[:1500])

