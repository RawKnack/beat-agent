import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np
import librosa


logger = logging.getLogger(__name__)

MINIMUM_DURATION_SECONDS = 0.5
SILENCE_THRESHOLD_DB = -60.0


@dataclass
class PreprocessedAudio:
    audio: np.ndarray
    sample_rate: int
    duration: float
    is_silent: bool
    rms_db: float


def to_mono(audio: np.ndarray) -> np.ndarray:
    """
    Averages channels to mono.
    Averaging preserves signal energy better than dropping a channel and is
    necessary so that the beat tracker operates on a single channel regardless
    of whether the source is stereo or multi-channel.
    """
    if audio.ndim == 1:
        return audio
    return librosa.to_mono(audio)


def resample(audio: np.ndarray, original_sr: int, target_sr: int) -> np.ndarray:
    """
    Resamples audio to target_sr.
    Required when a downstream model expects a fixed sample rate that differs
    from the recorded sample rate. Librosa uses a high-quality sinc resampler
    via soxr by default.
    """
    if original_sr == target_sr:
        return audio
    return librosa.resample(audio, orig_sr=original_sr, target_sr=target_sr)


def normalize_peak(audio: np.ndarray) -> np.ndarray:
    """
    Scales audio so the peak absolute value is 1.0.
    Keeps the onset strength envelope in a consistent range across quiet and
    loud recordings. Does not alter timing or rhythmic structure.
    """
    peak = float(np.max(np.abs(audio)))
    if peak < 1e-8:
        return audio
    return audio / peak


def compute_rms_db(audio: np.ndarray) -> float:
    rms = float(np.sqrt(np.mean(audio ** 2)))
    if rms < 1e-10:
        return -120.0
    return 20.0 * np.log10(rms)


def validate_duration(audio: np.ndarray, sample_rate: int) -> None:
    duration = len(audio) / sample_rate
    if duration < MINIMUM_DURATION_SECONDS:
        raise ValueError(
            f"Audio duration {duration:.3f}s is below the minimum "
            f"{MINIMUM_DURATION_SECONDS}s required for beat tracking."
        )


def preprocess_for_analysis(
    mono_audio: np.ndarray,
    sample_rate: int,
    target_sr: Optional[int] = None,
) -> PreprocessedAudio:
    validate_duration(mono_audio, sample_rate)

    audio = mono_audio.copy()

    if target_sr is not None and target_sr != sample_rate:
        audio = resample(audio, sample_rate, target_sr)
        effective_sr = target_sr
    else:
        effective_sr = sample_rate

    audio = normalize_peak(audio)

    rms_db = float(compute_rms_db(audio))
    is_silent = bool(rms_db < SILENCE_THRESHOLD_DB)

    if is_silent:
        logger.warning(
            "Audio RMS is %.1f dB, below silence threshold %.1f dB. "
            "Beat tracking will likely produce no results.",
            rms_db,
            SILENCE_THRESHOLD_DB,
        )

    return PreprocessedAudio(
        audio=audio,
        sample_rate=effective_sr,
        duration=float(len(audio) / effective_sr),
        is_silent=is_silent,
        rms_db=rms_db,
    )
