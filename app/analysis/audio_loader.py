import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf
import librosa


logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".wav", ".mp3", ".flac"}


@dataclass
class AudioMetadata:
    file_path: Path
    sample_rate: int
    duration: float
    num_channels: int
    bit_depth: Optional[int]
    format: str


@dataclass
class LoadedAudio:
    metadata: AudioMetadata
    original: np.ndarray
    mono: np.ndarray


def _probe_bit_depth(file_path: Path) -> Optional[int]:
    try:
        with sf.SoundFile(str(file_path)) as f:
            subtype = f.subtype
            for bits in (8, 16, 24, 32, 64):
                if str(bits) in subtype:
                    return bits
    except Exception:
        pass
    return None


def load_audio(file_path: Path) -> LoadedAudio:
    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(f"Audio file not found: {file_path}")

    extension = file_path.suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file extension '{extension}'. "
            f"Accepted: {sorted(SUPPORTED_EXTENSIONS)}"
        )

    if file_path.stat().st_size == 0:
        raise ValueError(f"Audio file is empty: {file_path}")

    try:
        original, sample_rate = librosa.load(
            str(file_path),
            sr=None,
            mono=False,
        )
    except Exception as exc:
        raise RuntimeError(
            f"Failed to decode audio file '{file_path.name}': {exc}"
        ) from exc

    if original.size == 0:
        raise ValueError(f"Audio file contains no samples: {file_path}")

    if original.ndim == 1:
        original_2d = original[np.newaxis, :]
        num_channels = 1
    else:
        original_2d = original
        num_channels = int(original.shape[0])

    num_samples = original_2d.shape[-1]
    duration = num_samples / sample_rate

    mono = librosa.to_mono(original_2d) if num_channels > 1 else original_2d[0]

    metadata = AudioMetadata(
        file_path=file_path,
        sample_rate=int(sample_rate),
        duration=float(duration),
        num_channels=num_channels,
        bit_depth=_probe_bit_depth(file_path),
        format=extension.lstrip(".").upper(),
    )

    logger.debug(
        "Loaded '%s': %.2fs, %dHz, %d ch, format=%s",
        file_path.name,
        duration,
        sample_rate,
        num_channels,
        metadata.format,
    )

    return LoadedAudio(metadata=metadata, original=original_2d, mono=mono)
