from typing import Literal, Tuple
import numpy as np


def ensure_2d(audio: np.ndarray) -> Tuple[np.ndarray, bool]:
    if audio.ndim == 1:
        return audio[np.newaxis, :], True
    return audio, False


def restore_shape(audio_2d: np.ndarray, was_1d: bool) -> np.ndarray:
    if was_1d:
        return audio_2d[0]
    return audio_2d


def find_nearest_zero_crossing(channel: np.ndarray, index: int, window: int = 256) -> int:
    length = len(channel)
    if index <= 0:
        return 0
    if index >= length:
        return length

    start = max(0, index - window)
    end = min(length, index + window)
    slice_region = channel[start:end]

    signs = np.signbit(slice_region)
    sign_changes = np.where(signs[:-1] != signs[1:])[0]

    if len(sign_changes) == 0:
        return index

    actual_indices = start + sign_changes
    closest_idx = actual_indices[np.argmin(np.abs(actual_indices - index))]
    return int(closest_idx)


def snap_boundary(audio: np.ndarray, sample_idx: int, sample_rate: int, max_search_ms: float = 5.0) -> int:
    search_window = int((max_search_ms / 1000.0) * sample_rate)
    mono_ref = audio[0] if audio.ndim > 1 else audio
    return find_nearest_zero_crossing(mono_ref, sample_idx, search_window)


def apply_micro_fade(segment: np.ndarray, sample_rate: int, fade_ms: float = 5.0) -> np.ndarray:
    audio_2d, was_1d = ensure_2d(segment.copy())
    num_samples = int((fade_ms / 1000.0) * sample_rate)
    num_samples = min(num_samples, audio_2d.shape[1] // 2)

    if num_samples <= 0:
        return restore_shape(audio_2d, was_1d)

    ramp_in = 0.5 * (1.0 - np.cos(np.linspace(0, np.pi, num_samples, endpoint=False)))
    ramp_out = 0.5 * (1.0 + np.cos(np.linspace(0, np.pi, num_samples, endpoint=False)))

    audio_2d[:, :num_samples] *= ramp_in
    audio_2d[:, -num_samples:] *= ramp_out

    return restore_shape(audio_2d, was_1d)


def crossfade_segments(seg_a: np.ndarray, seg_b: np.ndarray, sample_rate: int, crossfade_ms: float = 10.0) -> np.ndarray:
    if seg_a.shape[-1] == 0:
        return seg_b.copy()
    if seg_b.shape[-1] == 0:
        return seg_a.copy()

    a_2d, was_1d = ensure_2d(seg_a)
    b_2d, _ = ensure_2d(seg_b)

    xfade_len = int((crossfade_ms / 1000.0) * sample_rate)
    xfade_len = min(xfade_len, a_2d.shape[1], b_2d.shape[1])

    if xfade_len <= 1:
        joined = np.concatenate([a_2d, b_2d], axis=1)
        return restore_shape(joined, was_1d)

    t = np.linspace(0, 1, xfade_len, endpoint=True)
    gain_a = np.cos(t * (np.pi / 2.0))
    gain_b = np.sin(t * (np.pi / 2.0))

    overlap = (a_2d[:, -xfade_len:] * gain_a) + (b_2d[:, :xfade_len] * gain_b)

    joined = np.concatenate(
        [
            a_2d[:, :-xfade_len],
            overlap,
            b_2d[:, xfade_len:],
        ],
        axis=1,
    )
    return restore_shape(joined, was_1d)


def remove_range_audio(
    audio: np.ndarray,
    sample_rate: int,
    start_sec: float,
    end_sec: float,
    crossfade_ms: float = 10.0,
) -> np.ndarray:
    total_samples = audio.shape[-1]
    raw_start = int(round(start_sec * sample_rate))
    raw_end = int(round(end_sec * sample_rate))

    idx_start = max(0, min(total_samples, raw_start))
    idx_end = max(0, min(total_samples, raw_end))

    if idx_start >= idx_end:
        return audio.copy()

    idx_start = snap_boundary(audio, idx_start, sample_rate)
    idx_end = snap_boundary(audio, idx_end, sample_rate)

    audio_2d, was_1d = ensure_2d(audio)

    part_1 = audio_2d[:, :idx_start]
    part_2 = audio_2d[:, idx_end:]

    result = crossfade_segments(part_1, part_2, sample_rate, crossfade_ms)
    return restore_shape(result, was_1d)


def keep_only_range_audio(
    audio: np.ndarray,
    sample_rate: int,
    start_sec: float,
    end_sec: float,
    fade_ms: float = 5.0,
) -> np.ndarray:
    total_samples = audio.shape[-1]
    raw_start = int(round(start_sec * sample_rate))
    raw_end = int(round(end_sec * sample_rate))

    idx_start = max(0, min(total_samples, raw_start))
    idx_end = max(0, min(total_samples, raw_end))

    if idx_start >= idx_end:
        audio_2d, was_1d = ensure_2d(audio)
        empty = np.zeros((audio_2d.shape[0], 0), dtype=audio.dtype)
        return restore_shape(empty, was_1d)

    idx_start = snap_boundary(audio, idx_start, sample_rate)
    idx_end = snap_boundary(audio, idx_end, sample_rate)

    audio_2d, was_1d = ensure_2d(audio)
    extracted = audio_2d[:, idx_start:idx_end]
    faded = apply_micro_fade(extracted, sample_rate, fade_ms)
    return restore_shape(faded, was_1d)


def repeat_range_audio(
    audio: np.ndarray,
    sample_rate: int,
    start_sec: float,
    end_sec: float,
    times: int = 1,
    crossfade_ms: float = 10.0,
) -> np.ndarray:
    total_samples = audio.shape[-1]
    raw_start = int(round(start_sec * sample_rate))
    raw_end = int(round(end_sec * sample_rate))

    idx_start = max(0, min(total_samples, raw_start))
    idx_end = max(0, min(total_samples, raw_end))

    if idx_start >= idx_end or times < 1:
        return audio.copy()

    idx_start = snap_boundary(audio, idx_start, sample_rate)
    idx_end = snap_boundary(audio, idx_end, sample_rate)

    audio_2d, was_1d = ensure_2d(audio)

    prefix = audio_2d[:, :idx_start]
    chunk = audio_2d[:, idx_start:idx_end]
    suffix = audio_2d[:, idx_end:]

    repeated = chunk
    for _ in range(times):
        repeated = crossfade_segments(repeated, chunk, sample_rate, crossfade_ms)

    combined = crossfade_segments(prefix, repeated, sample_rate, crossfade_ms)
    full = crossfade_segments(combined, suffix, sample_rate, crossfade_ms)

    return restore_shape(full, was_1d)


def insert_range_audio(
    audio: np.ndarray,
    sample_rate: int,
    source_start_sec: float,
    source_end_sec: float,
    target_sec: float,
    crossfade_ms: float = 10.0,
) -> np.ndarray:
    total_samples = audio.shape[-1]
    raw_src_start = int(round(source_start_sec * sample_rate))
    raw_src_end = int(round(source_end_sec * sample_rate))
    raw_target = int(round(target_sec * sample_rate))

    idx_src_start = snap_boundary(audio, max(0, min(total_samples, raw_src_start)), sample_rate)
    idx_src_end = snap_boundary(audio, max(0, min(total_samples, raw_src_end)), sample_rate)
    idx_target = snap_boundary(audio, max(0, min(total_samples, raw_target)), sample_rate)

    if idx_src_start >= idx_src_end:
        return audio.copy()

    audio_2d, was_1d = ensure_2d(audio)

    source_chunk = audio_2d[:, idx_src_start:idx_src_end]
    target_prefix = audio_2d[:, :idx_target]
    target_suffix = audio_2d[:, idx_target:]

    with_insertion = crossfade_segments(target_prefix, source_chunk, sample_rate, crossfade_ms)
    full = crossfade_segments(with_insertion, target_suffix, sample_rate, crossfade_ms)

    return restore_shape(full, was_1d)


def apply_fade_audio(
    audio: np.ndarray,
    sample_rate: int,
    start_sec: float,
    end_sec: float,
    fade_type: Literal["in", "out"] = "out",
) -> np.ndarray:
    total_samples = audio.shape[-1]
    idx_start = max(0, min(total_samples, int(round(start_sec * sample_rate))))
    idx_end = max(0, min(total_samples, int(round(end_sec * sample_rate))))

    if idx_start >= idx_end:
        return audio.copy()

    audio_2d, was_1d = ensure_2d(audio.copy())
    fade_len = idx_end - idx_start

    t = np.linspace(0, 1, fade_len, endpoint=True)
    if fade_type == "in":
        gain_curve = 0.5 * (1.0 - np.cos(t * np.pi))
    else:
        gain_curve = 0.5 * (1.0 + np.cos(t * np.pi))

    audio_2d[:, idx_start:idx_end] *= gain_curve

    if fade_type == "out":
        audio_2d[:, idx_end:] = 0.0
    elif fade_type == "in":
        audio_2d[:, :idx_start] = 0.0

    return restore_shape(audio_2d, was_1d)


def apply_gain_audio(
    audio: np.ndarray,
    sample_rate: int,
    start_sec: float,
    end_sec: float,
    gain_db: float,
    ramp_ms: float = 5.0,
) -> np.ndarray:
    total_samples = audio.shape[-1]
    idx_start = max(0, min(total_samples, int(round(start_sec * sample_rate))))
    idx_end = max(0, min(total_samples, int(round(end_sec * sample_rate))))

    if idx_start >= idx_end:
        return audio.copy()

    audio_2d, was_1d = ensure_2d(audio.copy())
    linear_gain = float(10.0 ** (gain_db / 20.0))

    ramp_samples = min(int((ramp_ms / 1000.0) * sample_rate), (idx_end - idx_start) // 2)

    if ramp_samples > 1:
        ramp_up = np.linspace(1.0, linear_gain, ramp_samples)
        ramp_down = np.linspace(linear_gain, 1.0, ramp_samples)

        audio_2d[:, idx_start : idx_start + ramp_samples] *= ramp_up
        audio_2d[:, idx_start + ramp_samples : idx_end - ramp_samples] *= linear_gain
        audio_2d[:, idx_end - ramp_samples : idx_end] *= ramp_down
    else:
        audio_2d[:, idx_start:idx_end] *= linear_gain

    return restore_shape(audio_2d, was_1d)
