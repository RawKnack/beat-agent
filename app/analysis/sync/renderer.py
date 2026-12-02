import logging
from pathlib import Path
from typing import Tuple

import librosa
import numpy as np
import soundfile as sf

from app.config import settings

logger = logging.getLogger(__name__)


def apply_pitch_preserved_stretch(
    audio: np.ndarray,
    stretch_ratio: float,
) -> np.ndarray:
    if abs(stretch_ratio - 1.0) < 1e-4:
        return audio.copy()
    clamped_ratio = float(np.clip(stretch_ratio, 0.25, 4.0))
    return librosa.effects.time_stretch(audio, rate=clamped_ratio)


def align_audio_arrays(
    audio_a: np.ndarray,
    audio_b_stretched: np.ndarray,
    offset_seconds: float,
    sample_rate: int,
) -> Tuple[np.ndarray, np.ndarray]:
    offset_samples = int(round(offset_seconds * sample_rate))

    if offset_samples >= 0:
        b_shifted = np.pad(audio_b_stretched, (offset_samples, 0), mode="constant")
        a_shifted = audio_a.copy()
    else:
        abs_offset = abs(offset_samples)
        a_shifted = np.pad(audio_a, (abs_offset, 0), mode="constant")
        b_shifted = audio_b_stretched.copy()

    max_len = max(len(a_shifted), len(b_shifted))
    a_final = np.pad(a_shifted, (0, max_len - len(a_shifted)), mode="constant")
    b_final = np.pad(b_shifted, (0, max_len - len(b_shifted)), mode="constant")

    return a_final, b_final


def render_synchronized_audio(
    audio_a: np.ndarray,
    audio_b: np.ndarray,
    sample_rate: int,
    stretch_ratio: float,
    offset_seconds: float,
    sync_id: str,
    max_duration_seconds: float = 60.0,
) -> Path:
    stretched_b = apply_pitch_preserved_stretch(audio_b, stretch_ratio)
    aligned_a, aligned_b = align_audio_arrays(
        audio_a=audio_a,
        audio_b_stretched=stretched_b,
        offset_seconds=offset_seconds,
        sample_rate=sample_rate,
    )

    max_samples = int(max_duration_seconds * sample_rate)
    if len(aligned_a) > max_samples:
        aligned_a = aligned_a[:max_samples]
        aligned_b = aligned_b[:max_samples]

    mixed = 0.5 * aligned_a + 0.5 * aligned_b
    peak = float(np.max(np.abs(mixed)))
    if peak > 1e-6:
        mixed = (mixed / peak) * 0.95

    output_path = settings.outputs_dir / f"{sync_id}_synced.wav"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output_path), mixed.astype(np.float32), sample_rate)

    logger.info("Rendered synchronized preview: %s", output_path)
    return output_path
