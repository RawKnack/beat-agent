from typing import List, Optional, Tuple
import numpy as np

from app.schemas.beat_grid import Beat, BeatGrid, GridType, LocalTempoPoint, TimeSignature


def get_beat_duration_estimate(beats: List[Beat], default_bpm: float = 120.0) -> float:
    if len(beats) >= 2:
        intervals = [beats[i + 1].timestamp - beats[i].timestamp for i in range(len(beats) - 1)]
        valid_intervals = [dt for dt in intervals if dt > 0.05]
        if valid_intervals:
            return float(np.median(valid_intervals))
    return 60.0 / max(20.0, default_bpm)


def resolve_musical_bounds(
    grid: BeatGrid,
    start_beat: Optional[int] = None,
    end_beat: Optional[int] = None,
    start_bar: Optional[int] = None,
    end_bar: Optional[int] = None,
) -> Tuple[float, float, int, int, int, int]:
    beats = grid.beats
    if not beats:
        return 0.0, float(grid.duration), 1, 1, 1, 1

    beat_dur = get_beat_duration_estimate(beats, grid.tempo)

    if start_bar is not None:
        target_bar = start_bar
        bar_beats = [b for b in beats if b.bar_number == target_bar]
        if bar_beats:
            resolved_start_beat = bar_beats[0].beat_index
            start_time = bar_beats[0].timestamp
        else:
            resolved_start_beat = 1
            start_time = beats[0].timestamp

        if end_bar is not None:
            last_target_bar = end_bar
        else:
            last_target_bar = start_bar

        next_bar_beats = [b for b in beats if b.bar_number == last_target_bar + 1]
        if next_bar_beats:
            end_time = next_bar_beats[0].timestamp
            resolved_end_beat = next_bar_beats[0].beat_index - 1
        else:
            current_bar_beats = [b for b in beats if b.bar_number == last_target_bar]
            if current_bar_beats:
                resolved_end_beat = current_bar_beats[-1].beat_index
                end_time = min(float(grid.duration), current_bar_beats[-1].timestamp + beat_dur)
            else:
                resolved_end_beat = beats[-1].beat_index
                end_time = float(grid.duration)

        resolved_start_bar = start_bar
        resolved_end_bar = last_target_bar

    elif start_beat is not None:
        resolved_start_beat = max(1, min(len(beats), start_beat))
        start_time = beats[resolved_start_beat - 1].timestamp
        resolved_start_bar = beats[resolved_start_beat - 1].bar_number or 1

        if end_beat is not None:
            resolved_end_beat = max(resolved_start_beat, min(len(beats), end_beat))
            if resolved_end_beat < len(beats):
                end_time = beats[resolved_end_beat].timestamp
            else:
                end_time = min(float(grid.duration), beats[resolved_end_beat - 1].timestamp + beat_dur)
            resolved_end_bar = beats[resolved_end_beat - 1].bar_number or resolved_start_bar
        else:
            resolved_end_beat = resolved_start_beat
            if resolved_start_beat < len(beats):
                end_time = beats[resolved_start_beat].timestamp
            else:
                end_time = min(float(grid.duration), start_time + beat_dur)
            resolved_end_bar = resolved_start_bar

    else:
        resolved_start_beat = 1
        resolved_end_beat = len(beats)
        start_time = beats[0].timestamp
        end_time = float(grid.duration)
        resolved_start_bar = beats[0].bar_number or 1
        resolved_end_bar = beats[-1].bar_number or 1

    return (
        float(start_time),
        float(end_time),
        resolved_start_beat,
        resolved_end_beat,
        resolved_start_bar,
        resolved_end_bar,
    )


def reindex_beat_list(
    raw_beat_times: List[float],
    time_signature: TimeSignature,
    new_duration: float,
    preserve_downbeat_interval: int = 4,
) -> List[Beat]:
    sorted_times = sorted(list(set([round(t, 4) for t in raw_beat_times if 0.0 <= t <= new_duration])))
    if not sorted_times:
        return []

    bpb = time_signature.numerator if time_signature else 4
    beats: List[Beat] = []

    for idx, t in enumerate(sorted_times):
        beat_idx = idx + 1
        pos_in_bar = ((idx) % bpb) + 1
        bar_num = (idx // bpb) + 1
        is_downbeat = pos_in_bar == 1

        beats.append(
            Beat(
                timestamp=float(t),
                beat_index=beat_idx,
                bar_number=bar_num,
                position_in_bar=pos_in_bar,
                is_downbeat=is_downbeat,
                confidence=0.9,
            )
        )

    return beats


def build_transformed_grid(
    original_grid: BeatGrid,
    new_beats: List[Beat],
    new_duration: float,
) -> BeatGrid:
    if not new_beats:
        return BeatGrid(
            track_id=original_grid.track_id,
            tempo=original_grid.tempo,
            confidence=original_grid.confidence,
            time_signature=original_grid.time_signature,
            grid_type=GridType.CONSTANT,
            duration=max(0.0, new_duration),
            beats=[],
            downbeat_times=[],
            local_tempos=[],
            tracker=original_grid.tracker,
            tracker_version=original_grid.tracker_version,
            detection_metadata={"transformed": True},
        )

    intervals = [
        new_beats[i + 1].timestamp - new_beats[i].timestamp for i in range(len(new_beats) - 1)
    ]
    valid_intervals = [dt for dt in intervals if dt > 0.05]

    if valid_intervals:
        local_bpms = [60.0 / dt for dt in valid_intervals]
        mean_bpm = float(np.mean(local_bpms))
        std_bpm = float(np.std(local_bpms))
        grid_type = (
            GridType.VARIABLE if std_bpm >= 2.5 else GridType.CONSTANT
        )
    else:
        mean_bpm = original_grid.tempo
        grid_type = original_grid.grid_type

    tempo_changes: List[LocalTempoPoint] = []
    for i, dt in enumerate(intervals):
        if dt > 0.05:
            inst_bpm = 60.0 / dt
            tempo_changes.append(
                LocalTempoPoint(
                    timestamp=new_beats[i].timestamp,
                    local_bpm=round(float(inst_bpm), 2),
                    interval_seconds=round(float(dt), 4),
                    beat_index=new_beats[i].beat_index,
                )
            )

    downbeats = [b.timestamp for b in new_beats if b.is_downbeat]

    return BeatGrid(
        track_id=original_grid.track_id,
        tempo=round(mean_bpm, 2),
        confidence=original_grid.confidence,
        time_signature=original_grid.time_signature,
        grid_type=grid_type,
        duration=round(max(0.0, new_duration), 4),
        beats=new_beats,
        downbeat_times=downbeats,
        local_tempos=tempo_changes,
        tracker=original_grid.tracker,
        tracker_version=original_grid.tracker_version,
        detection_metadata={
            "transformed": True,
            "original_duration": original_grid.duration,
            "beat_count": len(new_beats),
        },
    )


def transform_grid_remove(
    grid: BeatGrid,
    start_sec: float,
    end_sec: float,
    new_duration: float,
) -> BeatGrid:
    delta_t = end_sec - start_sec
    new_beat_times: List[float] = []

    for b in grid.beats:
        if b.timestamp < start_sec:
            new_beat_times.append(b.timestamp)
        elif b.timestamp >= end_sec:
            new_beat_times.append(b.timestamp - delta_t)

    new_beats = reindex_beat_list(
        new_beat_times,
        grid.time_signature,
        new_duration,
    )
    return build_transformed_grid(grid, new_beats, new_duration)


def transform_grid_keep_only(
    grid: BeatGrid,
    start_sec: float,
    end_sec: float,
    new_duration: float,
) -> BeatGrid:
    new_beat_times: List[float] = []

    for b in grid.beats:
        if start_sec <= b.timestamp < end_sec:
            new_beat_times.append(b.timestamp - start_sec)

    new_beats = reindex_beat_list(
        new_beat_times,
        grid.time_signature,
        new_duration,
    )
    return build_transformed_grid(grid, new_beats, new_duration)


def transform_grid_repeat(
    grid: BeatGrid,
    start_sec: float,
    end_sec: float,
    times: int,
    new_duration: float,
) -> BeatGrid:
    chunk_dur = end_sec - start_sec
    chunk_beat_offsets = [b.timestamp - start_sec for b in grid.beats if start_sec <= b.timestamp < end_sec]

    new_beat_times: List[float] = []

    for b in grid.beats:
        if b.timestamp < start_sec:
            new_beat_times.append(b.timestamp)
        elif b.timestamp >= end_sec:
            shift = times * chunk_dur
            new_beat_times.append(b.timestamp + shift)

    for rep in range(times + 1):
        base = start_sec + (rep * chunk_dur)
        for offset in chunk_beat_offsets:
            new_beat_times.append(base + offset)

    new_beats = reindex_beat_list(
        new_beat_times,
        grid.time_signature,
        new_duration,
    )
    return build_transformed_grid(grid, new_beats, new_duration)


def transform_grid_insert(
    grid: BeatGrid,
    source_start_sec: float,
    source_end_sec: float,
    target_sec: float,
    new_duration: float,
) -> BeatGrid:
    chunk_dur = source_end_sec - source_start_sec
    chunk_beat_offsets = [
        b.timestamp - source_start_sec for b in grid.beats if source_start_sec <= b.timestamp < source_end_sec
    ]

    new_beat_times: List[float] = []

    for b in grid.beats:
        if b.timestamp < target_sec:
            new_beat_times.append(b.timestamp)
        else:
            new_beat_times.append(b.timestamp + chunk_dur)

    for offset in chunk_beat_offsets:
        new_beat_times.append(target_sec + offset)

    new_beats = reindex_beat_list(
        new_beat_times,
        grid.time_signature,
        new_duration,
    )
    return build_transformed_grid(grid, new_beats, new_duration)
