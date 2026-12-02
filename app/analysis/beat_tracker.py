from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import numpy as np

from app.analysis.trackers.factory import get_tracker

MINIMUM_BEATS_FOR_VALID_RESULT = 2


@dataclass
class BeatTrackingResult:
    bpm: float
    beat_times: np.ndarray
    beat_frames: np.ndarray
    onset_envelope: np.ndarray
    confidence: float
    tracker: str = "librosa-baseline"
    downbeat_times: np.ndarray = field(
        default_factory=lambda: np.array([], dtype=np.float64)
    )
    tracker_version: str = "1.0.0"
    metadata: Dict[str, Any] = field(default_factory=dict)


def track_beats(
    audio: np.ndarray,
    sample_rate: int,
    tracker_name: Optional[str] = None,
) -> BeatTrackingResult:
    tracker = get_tracker(tracker_name)
    output = tracker.track(audio, sample_rate)

    if len(output.beat_times) > 0:
        hop_length = 512
        beat_frames = np.round(output.beat_times * sample_rate / hop_length).astype(
            np.int32
        )
    else:
        beat_frames = np.array([], dtype=np.int32)

    return BeatTrackingResult(
        bpm=output.bpm,
        beat_times=output.beat_times,
        beat_frames=beat_frames,
        onset_envelope=np.array([], dtype=np.float64),
        confidence=output.confidence,
        tracker=output.tracker_name,
        downbeat_times=output.downbeat_times,
        tracker_version=output.tracker_version,
        metadata=output.metadata,
    )
