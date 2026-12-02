import logging
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from app.config import settings
from app.schemas.beat_grid import (
    Beat,
    BeatGrid,
    GridType,
    LocalTempoPoint,
    TimeSignature,
)

logger = logging.getLogger(__name__)

DEFAULT_TIME_SIGNATURE = TimeSignature(numerator=4, denominator=4)
BEAT_INDEX_CONVENTION = "one-based"
BAR_NUMBER_CONVENTION = "one-based"


def calculate_local_tempos(beat_times: np.ndarray) -> List[LocalTempoPoint]:
    if len(beat_times) < 2:
        return []

    local_tempos: List[LocalTempoPoint] = []
    intervals = np.diff(beat_times)

    for i, interval in enumerate(intervals):
        interval_val = float(interval)
        if interval_val <= 0.01:
            continue
        local_bpm = float(60.0 / interval_val)
        local_tempos.append(
            LocalTempoPoint(
                beat_index=i + 1,
                timestamp=float(beat_times[i]),
                interval_seconds=round(interval_val, 6),
                local_bpm=round(local_bpm, 2),
            )
        )
    return local_tempos


def classify_grid_type(
    local_tempos: List[LocalTempoPoint],
    threshold_bpm: Optional[float] = None,
) -> Tuple[GridType, float]:
    if len(local_tempos) < 3:
        return GridType.CONSTANT, 0.0

    threshold = (
        threshold_bpm
        if threshold_bpm is not None
        else settings.variable_tempo_threshold_bpm
    )
    bpms = np.array([point.local_bpm for point in local_tempos], dtype=np.float64)
    std_bpm = float(np.std(bpms))
    grid_type = GridType.VARIABLE if std_bpm > threshold else GridType.CONSTANT
    return grid_type, round(std_bpm, 2)


def match_downbeats_to_beats(
    beat_times: np.ndarray,
    downbeat_times: np.ndarray,
    max_tolerance_s: float = 0.07,
) -> Set[int]:
    if len(beat_times) == 0 or len(downbeat_times) == 0:
        return set()

    matched_indices: Set[int] = set()
    for downbeat in downbeat_times:
        time_differences = np.abs(beat_times - downbeat)
        closest_idx = int(np.argmin(time_differences))
        min_diff = time_differences[closest_idx]
        if min_diff <= max_tolerance_s:
            matched_indices.add(closest_idx)
    return matched_indices


def infer_time_signature_from_downbeats(
    beat_count: int,
    downbeat_indices: Set[int],
) -> Optional[TimeSignature]:
    sorted_downbeat_indices = sorted(downbeat_indices)
    if len(sorted_downbeat_indices) < 2:
        return None

    bar_lengths = np.diff(sorted_downbeat_indices)
    valid_lengths = bar_lengths[(bar_lengths >= 2) & (bar_lengths <= 16)]
    if len(valid_lengths) == 0:
        return None

    unique_counts, occurrences = np.unique(valid_lengths, return_counts=True)
    dominant_beats_per_bar = int(unique_counts[np.argmax(occurrences)])

    if dominant_beats_per_bar in (2, 3, 4, 6, 8, 12):
        denominator = 8 if dominant_beats_per_bar in (6, 12) else 4
        return TimeSignature(numerator=dominant_beats_per_bar, denominator=denominator)
    return None


def assign_bars_and_positions(
    beat_times: np.ndarray,
    downbeat_indices: Set[int],
    fallback_beats_per_bar: int = 4,
) -> Tuple[List[Beat], Optional[TimeSignature]]:
    total_beats = len(beat_times)
    if total_beats == 0:
        return [], None

    has_genuine_downbeats = len(downbeat_indices) > 0

    if not has_genuine_downbeats:
        beats: List[Beat] = []
        for i, timestamp in enumerate(beat_times):
            beat_index = i + 1
            bar_number = (i // fallback_beats_per_bar) + 1
            position_in_bar = (i % fallback_beats_per_bar) + 1
            beats.append(
                Beat(
                    beat_index=beat_index,
                    timestamp=float(timestamp),
                    bar_number=bar_number,
                    position_in_bar=position_in_bar,
                    is_downbeat=False,
                )
            )
        return beats, None

    sorted_downbeats = sorted(downbeat_indices)
    first_downbeat_idx = sorted_downbeats[0]
    inferred_time_sig = infer_time_signature_from_downbeats(
        total_beats, downbeat_indices
    )

    beats_list: List[Beat] = []
    current_bar = 0
    current_pos_in_bar = 1
    has_reached_first_downbeat = False

    for i, timestamp in enumerate(beat_times):
        beat_idx = i + 1
        is_downbeat = i in downbeat_indices

        if is_downbeat:
            if not has_reached_first_downbeat:
                has_reached_first_downbeat = True
                current_bar = 1
            else:
                current_bar += 1
            current_pos_in_bar = 1
        elif not has_reached_first_downbeat:
            pickup_offset = first_downbeat_idx - i
            current_bar = 0
            current_pos_in_bar = max(1, fallback_beats_per_bar - pickup_offset + 1)
        else:
            current_pos_in_bar += 1

        beats_list.append(
            Beat(
                beat_index=beat_idx,
                timestamp=float(timestamp),
                bar_number=current_bar,
                position_in_bar=current_pos_in_bar,
                is_downbeat=is_downbeat,
            )
        )

    return beats_list, inferred_time_sig


def build_beat_grid(
    track_id: str,
    duration: float,
    bpm: float,
    beat_times: np.ndarray,
    confidence: float,
    downbeat_times: Optional[np.ndarray] = None,
    time_signature: Optional[TimeSignature] = None,
    tracker_name: str = "librosa-baseline",
    tracker_version: str = "1.0.0",
    detection_metadata: Optional[Dict[str, Any]] = None,
) -> BeatGrid:
    if downbeat_times is not None:
        effective_downbeat_times = downbeat_times
        is_legacy_call = False
    else:
        effective_downbeat_times = np.array([], dtype=np.float64)
        is_legacy_call = True

    meta = dict(detection_metadata or {})

    local_tempos = calculate_local_tempos(beat_times)
    grid_type, tempo_std_bpm = classify_grid_type(local_tempos)
    meta["local_tempo_std_bpm"] = tempo_std_bpm

    matched_downbeat_indices = match_downbeats_to_beats(
        beat_times, effective_downbeat_times
    )
    has_genuine_downbeats = len(matched_downbeat_indices) > 0
    meta["genuine_downbeats_detected"] = has_genuine_downbeats
    meta["downbeat_match_count"] = len(matched_downbeat_indices)

    fallback_beats = time_signature.numerator if time_signature else 4
    beats, detected_time_sig = assign_bars_and_positions(
        beat_times,
        matched_downbeat_indices,
        fallback_beats_per_bar=fallback_beats,
    )

    for i, beat in enumerate(beats):
        if i < len(local_tempos):
            beat.local_bpm = local_tempos[i].local_bpm

    final_time_sig = time_signature or detected_time_sig
    if final_time_sig is None and not has_genuine_downbeats:
        final_time_sig = DEFAULT_TIME_SIGNATURE

    if is_legacy_call:
        downbeat_timestamps_output = [
            float(b.timestamp) for b in beats if b.position_in_bar == 1
        ]
        meta["downbeats_inferred"] = True
    else:
        downbeat_timestamps_output = [
            float(b.timestamp) for b in beats if b.is_downbeat
        ]
        if len(downbeat_timestamps_output) == 0 and len(effective_downbeat_times) > 0:
            downbeat_timestamps_output = [float(t) for t in effective_downbeat_times]
        meta["downbeats_inferred"] = not has_genuine_downbeats

    downbeat_conf = (
        confidence if has_genuine_downbeats else (0.0 if len(beat_times) == 0 else None)
    )

    return BeatGrid(
        track_id=track_id,
        duration=duration,
        tempo=round(bpm, 2),
        time_signature=final_time_sig,
        beats=beats,
        downbeat_times=downbeat_timestamps_output,
        confidence=round(confidence, 4),
        downbeat_confidence=round(downbeat_conf, 4) if downbeat_conf is not None else None,
        grid_type=grid_type,
        beat_index_convention=BEAT_INDEX_CONVENTION,
        bar_number_convention=BAR_NUMBER_CONVENTION,
        tracker=tracker_name,
        tracker_version=tracker_version,
        local_tempos=local_tempos,
        detection_metadata=meta,
    )
