import io
import struct
import wave
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from app.analysis.audio_loader import load_audio, SUPPORTED_EXTENSIONS


def _write_wav(path: Path, num_channels: int = 1, num_frames: int = 44100, sr: int = 44100):
    samples = (np.random.randn(num_channels, num_frames) * 0.5).astype(np.float32)
    sf.write(str(path), samples.T if num_channels > 1 else samples[0], sr)


def test_load_mono_wav(tmp_path):
    wav_path = tmp_path / "mono.wav"
    _write_wav(wav_path, num_channels=1)

    result = load_audio(wav_path)

    assert result.metadata.num_channels == 1
    assert result.metadata.sample_rate == 44100
    assert result.metadata.duration == pytest.approx(1.0, abs=0.01)
    assert result.metadata.format == "WAV"
    assert result.mono.ndim == 1
    assert len(result.mono) == 44100


def test_load_stereo_wav(tmp_path):
    wav_path = tmp_path / "stereo.wav"
    _write_wav(wav_path, num_channels=2)

    result = load_audio(wav_path)

    assert result.metadata.num_channels == 2
    assert result.original.shape[0] == 2
    assert result.mono.ndim == 1


def test_mono_conversion_averages_channels(tmp_path):
    wav_path = tmp_path / "stereo.wav"
    sr = 22050
    num_frames = sr
    left = np.ones(num_frames, dtype=np.float32) * 0.5
    right = np.ones(num_frames, dtype=np.float32) * 0.5
    stereo = np.stack([left, right], axis=1)
    sf.write(str(wav_path), stereo, sr)

    result = load_audio(wav_path)

    assert result.mono.ndim == 1
    assert np.allclose(result.mono, 0.5, atol=1e-3), (
        "Stereo-to-mono of two identical 0.5 channels should produce ~0.5"
    )


def test_load_flac(tmp_path):
    flac_path = tmp_path / "test.flac"
    samples = (np.random.randn(22050) * 0.3).astype(np.float32)
    sf.write(str(flac_path), samples, 22050)

    result = load_audio(flac_path)

    assert result.metadata.format == "FLAC"
    assert result.metadata.sample_rate == 22050


def test_nonexistent_file_raises():
    with pytest.raises(FileNotFoundError):
        load_audio(Path("/no/such/file.wav"))


def test_empty_file_raises(tmp_path):
    empty = tmp_path / "empty.wav"
    empty.write_bytes(b"")
    with pytest.raises(ValueError, match="empty"):
        load_audio(empty)


def test_unsupported_extension_raises(tmp_path):
    ogg = tmp_path / "audio.ogg"
    ogg.write_bytes(b"fake")
    with pytest.raises(ValueError, match="Unsupported"):
        load_audio(ogg)


def test_corrupted_wav_raises(tmp_path):
    bad = tmp_path / "corrupt.wav"
    bad.write_bytes(b"THIS IS NOT A WAV FILE AT ALL")
    with pytest.raises(RuntimeError):
        load_audio(bad)


def test_bit_depth_detected_for_pcm_wav(tmp_path):
    wav_path = tmp_path / "pcm16.wav"
    samples = (np.random.randn(44100) * 0.3).astype(np.float32)
    sf.write(str(wav_path), samples, 44100, subtype="PCM_16")

    result = load_audio(wav_path)

    assert result.metadata.bit_depth == 16


def test_original_sample_rate_preserved(tmp_path):
    wav_path = tmp_path / "hires.wav"
    samples = (np.random.randn(48000) * 0.3).astype(np.float32)
    sf.write(str(wav_path), samples, 48000)

    result = load_audio(wav_path)

    assert result.metadata.sample_rate == 48000
