import logging
import librosa
import numpy as np

from app.analysis.trackers.base import BaseBeatTracker, TrackerOutput

logger = logging.getLogger(__name__)

MINIMUM_BEATS_FOR_VALID_RESULT = 2


class LibrosaBaselineTracker(BaseBeatTracker):
    @property
    def name(self) -> str:
        return "librosa-baseline"

    @property
    def version(self) -> str:
        return librosa.__version__

    def _compute_confidence(
        self,
        onset_envelope: np.ndarray,
        beat_frames: np.ndarray,
    ) -> float:
        if len(beat_frames) == 0 or onset_envelope.max() < 1e-6:
            return 0.0

        valid_frames = beat_frames[beat_frames < len(onset_envelope)]
        if len(valid_frames) == 0:
            return 0.0

        beat_strength = float(onset_envelope[valid_frames].mean())
        global_mean = float(onset_envelope.mean())

        if global_mean < 1e-6:
            return 0.0

        return float(np.clip(beat_strength / (global_mean * 2.0), 0.0, 1.0))

    def track(self, audio: np.ndarray, sample_rate: int) -> TrackerOutput:
        if np.max(np.abs(audio)) < 1e-6:
            logger.warning("Audio is silent; returning empty beat tracking result.")
            return TrackerOutput(
                bpm=0.0,
                beat_times=np.array([], dtype=np.float64),
                downbeat_times=np.array([], dtype=np.float64),
                confidence=0.0,
                tracker_name=self.name,
                tracker_version=self.version,
                metadata={"reason": "silent_audio", "genuine_downbeats": False},
            )

        onset_envelope = librosa.onset.onset_strength(y=audio, sr=sample_rate)
        bpm_raw, beat_frames = librosa.beat.beat_track(
            onset_envelope=onset_envelope,
            sr=sample_rate,
        )

        bpm = float(np.atleast_1d(bpm_raw)[0])
        beat_times = librosa.frames_to_time(beat_frames, sr=sample_rate)
        confidence = self._compute_confidence(onset_envelope, beat_frames)

        return TrackerOutput(
            bpm=bpm,
            beat_times=beat_times,
            downbeat_times=np.array([], dtype=np.float64),
            confidence=confidence,
            tracker_name=self.name,
            tracker_version=self.version,
            metadata={
                "frame_count": len(beat_frames),
                "genuine_downbeats": False,
            },
        )
