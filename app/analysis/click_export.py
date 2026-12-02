import logging

import numpy as np
import librosa


logger = logging.getLogger(__name__)

BEAT_CLICK_FREQ_HZ = 1000.0
DOWNBEAT_CLICK_FREQ_HZ = 1500.0
BEAT_CLICK_DURATION_S = 0.05
DOWNBEAT_CLICK_DURATION_S = 0.08
BEAT_CLICK_AMPLITUDE = 0.4
DOWNBEAT_CLICK_AMPLITUDE = 0.9


def generate_click_track(
    original_audio: np.ndarray,
    sample_rate: int,
    beat_times: np.ndarray,
    downbeat_times: list[float],
) -> np.ndarray:
    if original_audio.ndim != 1:
        raise ValueError(
            "original_audio must be a 1-D mono array. "
            f"Got shape {original_audio.shape}."
        )

    output = original_audio.copy()

    if len(beat_times) == 0:
        logger.warning("No beat times provided; returning original audio unchanged.")
        return output

    downbeat_set = {round(t, 6) for t in downbeat_times}

    beat_click = librosa.clicks(
        times=beat_times,
        sr=sample_rate,
        length=len(output),
        click_freq=BEAT_CLICK_FREQ_HZ,
        click_duration=BEAT_CLICK_DURATION_S,
    ) * BEAT_CLICK_AMPLITUDE

    downbeat_arr = np.array(
        [t for t in beat_times if round(t, 6) in downbeat_set],
        dtype=np.float64,
    )

    if len(downbeat_arr) > 0:
        downbeat_click = librosa.clicks(
            times=downbeat_arr,
            sr=sample_rate,
            length=len(output),
            click_freq=DOWNBEAT_CLICK_FREQ_HZ,
            click_duration=DOWNBEAT_CLICK_DURATION_S,
        ) * DOWNBEAT_CLICK_AMPLITUDE
        beat_click = beat_click + downbeat_click

    result = output + beat_click
    return np.clip(result, -1.0, 1.0)
