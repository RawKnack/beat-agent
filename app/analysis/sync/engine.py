from typing import List, Optional, Tuple

import numpy as np

from app.schemas.beat_grid import BeatGrid
from app.schemas.sync import (
    BeatCorrespondence,
    DownbeatAlignmentInfo,
    SyncMetrics,
    SyncResult,
    SyncStatus,
)


def _find_anchor_downbeat(
    grid: BeatGrid,
    target_bar: Optional[int] = None,
) -> Tuple[float, int]:
    if target_bar is not None:
        for beat in grid.beats:
            if beat.bar_number == target_bar and (beat.is_downbeat or beat.position_in_bar == 1):
                return float(beat.timestamp), target_bar

    if len(grid.downbeat_times) > 0:
        first_downbeat = float(grid.downbeat_times[0])
        bar_num = 1
        for beat in grid.beats:
            if abs(beat.timestamp - first_downbeat) < 0.05 and beat.bar_number is not None:
                bar_num = beat.bar_number
                break
        return first_downbeat, bar_num

    if len(grid.beats) > 0:
        for beat in grid.beats:
            if beat.position_in_bar == 1 and beat.bar_number is not None:
                return float(beat.timestamp), beat.bar_number
        return float(grid.beats[0].timestamp), 1

    return 0.0, 1


def compute_synchronization(
    grid_a: BeatGrid,
    grid_b: BeatGrid,
    anchor_bar_a: Optional[int] = None,
    anchor_bar_b: Optional[int] = None,
) -> SyncResult:
    beats_a = np.array([b.timestamp for b in grid_a.beats], dtype=np.float64)
    beats_b = np.array([b.timestamp for b in grid_b.beats], dtype=np.float64)

    if len(beats_a) < 2 or len(beats_b) < 2 or grid_a.tempo <= 0.0 or grid_b.tempo <= 0.0:
        return SyncResult(
            track_a_id=grid_a.track_id,
            track_b_id=grid_b.track_id,
            tempo_a=grid_a.tempo,
            tempo_b=grid_b.tempo,
            estimated_initial_offset_seconds=0.0,
            tempo_ratio=1.0,
            applied_stretch_ratio=1.0,
            applied_offset_seconds=0.0,
            confidence=0.0,
            status=SyncStatus.INSUFFICIENT_DATA,
            metrics=SyncMetrics(
                mean_absolute_error_ms=999.0,
                median_error_ms=999.0,
                max_error_ms=999.0,
                residual_offset_ms=0.0,
                tempo_mismatch_bpm=abs(grid_a.tempo - grid_b.tempo),
            ),
            metadata={"reason": "insufficient_beats_or_zero_tempo"},
        )

    tempo_ratio = float(grid_a.tempo / grid_b.tempo)
    initial_offset = float(beats_a[0] - beats_b[0])

    if tempo_ratio < 0.5 or tempo_ratio > 2.0:
        return SyncResult(
            track_a_id=grid_a.track_id,
            track_b_id=grid_b.track_id,
            tempo_a=grid_a.tempo,
            tempo_b=grid_b.tempo,
            estimated_initial_offset_seconds=initial_offset,
            tempo_ratio=round(tempo_ratio, 6),
            applied_stretch_ratio=round(tempo_ratio, 6),
            applied_offset_seconds=0.0,
            confidence=0.1,
            status=SyncStatus.INCOMPATIBLE_RHYTHM,
            metrics=SyncMetrics(
                mean_absolute_error_ms=999.0,
                median_error_ms=999.0,
                max_error_ms=999.0,
                residual_offset_ms=0.0,
                tempo_mismatch_bpm=abs(grid_a.tempo - grid_b.tempo),
            ),
            metadata={"reason": "extreme_tempo_ratio", "tempo_ratio": tempo_ratio},
        )

    anchor_time_a, bar_a = _find_anchor_downbeat(grid_a, anchor_bar_a)
    anchor_time_b, bar_b = _find_anchor_downbeat(grid_b, anchor_bar_b)

    applied_stretch = tempo_ratio
    applied_offset = float(anchor_time_a - (anchor_time_b / applied_stretch))

    aligned_beats_b = (beats_b / applied_stretch) + applied_offset
    aligned_anchor_time_b = (anchor_time_b / applied_stretch) + applied_offset
    downbeat_offset_ms = float((aligned_anchor_time_b - anchor_time_a) * 1000.0)

    downbeat_info = DownbeatAlignmentInfo(
        target_downbeat_time_a=round(anchor_time_a, 4),
        aligned_downbeat_time_b=round(aligned_anchor_time_b, 4),
        downbeat_offset_ms=round(downbeat_offset_ms, 2),
        anchor_bar_a=bar_a,
        anchor_bar_b=bar_b,
    )

    beat_period_a = 60.0 / grid_a.tempo
    matching_tolerance = beat_period_a * 0.45

    correspondences: List[BeatCorrespondence] = []
    error_list: List[float] = []
    signed_diffs: List[float] = []

    for idx_b, t_b_aligned in enumerate(aligned_beats_b):
        diffs = np.abs(beats_a - t_b_aligned)
        closest_idx_a = int(np.argmin(diffs))
        min_diff = float(diffs[closest_idx_a])

        if min_diff <= matching_tolerance:
            err_ms = float(min_diff * 1000.0)
            error_list.append(err_ms)
            signed_diffs.append(float((t_b_aligned - beats_a[closest_idx_a]) * 1000.0))
            correspondences.append(
                BeatCorrespondence(
                    beat_index_a=closest_idx_a + 1,
                    beat_time_a=round(float(beats_a[closest_idx_a]), 4),
                    beat_index_b=idx_b + 1,
                    aligned_beat_time_b=round(float(t_b_aligned), 4),
                    alignment_error_ms=round(err_ms, 2),
                )
            )

    if len(error_list) > 0:
        mae_ms = float(np.mean(error_list))
        med_ms = float(np.median(error_list))
        max_ms = float(np.max(error_list))
        residual_offset = float(np.mean(signed_diffs))
    else:
        mae_ms = 999.0
        med_ms = 999.0
        max_ms = 999.0
        residual_offset = 0.0

    tempo_mismatch = float(abs(grid_a.tempo - (grid_b.tempo * applied_stretch)))

    base_confidence = float(np.sqrt(grid_a.confidence * grid_b.confidence))
    overlap_ratio = len(correspondences) / max(1, min(len(beats_a), len(beats_b)))

    if mae_ms <= 10.0 and med_ms <= 5.0 and len(correspondences) >= 2:
        sync_status = SyncStatus.SYNCHRONIZED
        sync_confidence = float(np.clip(base_confidence * 0.95 * overlap_ratio, 0.4, 0.98))
    elif mae_ms <= 25.0 and len(correspondences) >= 2:
        sync_status = SyncStatus.SYNCHRONIZATION_POSSIBLE
        sync_confidence = float(np.clip(base_confidence * 0.75 * overlap_ratio, 0.25, 0.85))
    else:
        sync_status = SyncStatus.LOW_CONFIDENCE
        sync_confidence = float(np.clip(base_confidence * 0.35, 0.05, 0.50))

    if grid_a.confidence < 0.3 or grid_b.confidence < 0.3:
        sync_status = SyncStatus.LOW_CONFIDENCE

    return SyncResult(
        track_a_id=grid_a.track_id,
        track_b_id=grid_b.track_id,
        tempo_a=round(grid_a.tempo, 2),
        tempo_b=round(grid_b.tempo, 2),
        estimated_initial_offset_seconds=round(initial_offset, 4),
        tempo_ratio=round(tempo_ratio, 6),
        applied_stretch_ratio=round(applied_stretch, 6),
        applied_offset_seconds=round(applied_offset, 4),
        beat_correspondences=correspondences,
        downbeat_alignment=downbeat_info,
        confidence=round(sync_confidence, 4),
        status=sync_status,
        metrics=SyncMetrics(
            mean_absolute_error_ms=round(mae_ms, 2),
            median_error_ms=round(med_ms, 2),
            max_error_ms=round(max_ms, 2),
            downbeat_error_ms=round(abs(downbeat_offset_ms), 2),
            residual_offset_ms=round(residual_offset, 2),
            tempo_mismatch_bpm=round(tempo_mismatch, 2),
        ),
        metadata={
            "matched_beat_count": len(correspondences),
            "overlap_ratio": round(overlap_ratio, 4),
            "target_downbeat_a": round(anchor_time_a, 4),
            "target_downbeat_b": round(anchor_time_b, 4),
        },
    )
