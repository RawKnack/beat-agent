import logging
from typing import Optional

import numpy as np

from app.analysis.trackers.base import BaseBeatTracker, TrackerOutput

logger = logging.getLogger(__name__)


class BeatThisTracker(BaseBeatTracker):
    _shared_model = None

    def __init__(self, checkpoint_path: str = "final0", device: str = "cpu"):
        self._checkpoint_path = checkpoint_path
        self._device = device

    @property
    def name(self) -> str:
        return "beat_this"

    @property
    def version(self) -> str:
        return "1.1.0"

    def _get_model(self):
        if BeatThisTracker._shared_model is None:
            from beat_this.inference import Audio2Beats
            BeatThisTracker._shared_model = Audio2Beats(
                checkpoint_path=self._checkpoint_path,
                device=self._device,
                dbn=False,
            )
        return BeatThisTracker._shared_model

    def _estimate_bpm_from_beats(self, beat_times: np.ndarray) -> float:
        if len(beat_times) < 2:
            return 0.0
        intervals = np.diff(beat_times)
        valid_intervals = intervals[intervals > 0.1]
        if len(valid_intervals) == 0:
            return 0.0
        median_interval = float(np.median(valid_intervals))
        return float(60.0 / median_interval)

    def _compute_confidence(self, beat_times: np.ndarray) -> float:
        if len(beat_times) < 3:
            return 0.0 if len(beat_times) == 0 else 0.3
        intervals = np.diff(beat_times)
        valid_intervals = intervals[intervals > 0.05]
        if len(valid_intervals) < 2:
            return 0.0
        mean_interval = float(np.mean(valid_intervals))
        std_interval = float(np.std(valid_intervals))
        if mean_interval < 1e-6:
            return 0.0
        coefficient_of_variation = std_interval / mean_interval
        score = 1.0 - min(1.0, coefficient_of_variation * 1.5)
        return float(np.clip(score, 0.1, 1.0))

    def track(self, audio: np.ndarray, sample_rate: int) -> TrackerOutput:
        if np.max(np.abs(audio)) < 1e-6:
            logger.warning("Audio is silent; returning empty Beat This! tracking result.")
            return TrackerOutput(
                bpm=0.0,
                beat_times=np.array([], dtype=np.float64),
                downbeat_times=np.array([], dtype=np.float64),
                confidence=0.0,
                tracker_name=self.name,
                tracker_version=self.version,
                metadata={"reason": "silent_audio", "genuine_downbeats": True},
            )

        try:
            model = self._get_model()
            beats, downbeats = model(audio, sample_rate)
            beats_arr = np.asarray(beats, dtype=np.float64)
            downbeats_arr = np.asarray(downbeats, dtype=np.float64)

            beats_sorted = np.sort(beats_arr)
            downbeats_sorted = np.sort(downbeats_arr)

            bpm = self._estimate_bpm_from_beats(beats_sorted)
            confidence = self._compute_confidence(beats_sorted)

            return TrackerOutput(
                bpm=bpm,
                beat_times=beats_sorted,
                downbeat_times=downbeats_sorted,
                confidence=confidence,
                tracker_name=self.name,
                tracker_version=self.version,
                metadata={
                    "genuine_downbeats": True,
                    "downbeat_count": len(downbeats_sorted),
                },
            )
        except Exception as exc:
            logger.exception("Beat This! tracking failed: %s", exc)
            raise RuntimeError(f"Beat This! execution error: {exc}") from exc
