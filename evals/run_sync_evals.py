#!/usr/bin/env python
import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from app.analysis.grid_builder import build_beat_grid
from app.analysis.sync.engine import compute_synchronization
from app.schemas.beat_grid import BeatGrid, TimeSignature
from app.services.sync_service import synchronize_audio_files


def create_synthetic_pulse_track(
    bpm: float,
    duration_s: float = 8.0,
    sample_rate: int = 22050,
    offset_s: float = 0.0,
    beats_per_bar: int = 4,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    total_samples = int(sample_rate * duration_s)
    audio = np.zeros(total_samples, dtype=np.float32)

    beat_period = 60.0 / bpm
    raw_beats = np.arange(offset_s, duration_s, beat_period)
    beat_times = raw_beats[raw_beats >= 0.0]

    downbeats: List[float] = []
    pulse_width = int(sample_rate * 0.02)

    for i, bt in enumerate(beat_times):
        center = int(bt * sample_rate)
        is_downbeat = (i % beats_per_bar == 0)
        freq = 90.0 if is_downbeat else 180.0
        start = max(0, center - pulse_width // 2)
        end = min(total_samples, center + pulse_width // 2)
        if end > start:
            t = np.linspace(0, (end - start) / sample_rate, end - start, endpoint=False)
            env = np.hanning(end - start)
            pulse = np.sin(2 * np.pi * freq * t) * env
            if is_downbeat:
                pulse *= 1.8
                downbeats.append(float(bt))
            audio[start:end] += pulse.astype(np.float32)

    peak = float(np.max(np.abs(audio)))
    if peak > 0:
        audio /= peak

    return audio, beat_times, np.array(downbeats, dtype=np.float64)


def run_synthetic_benchmark_suite() -> List[Dict[str, Any]]:
    scenarios = [
        {"name": "identical_tempo_aligned", "bpm_a": 120.0, "bpm_b": 120.0, "offset_b": 0.0},
        {"name": "identical_tempo_with_offset", "bpm_a": 120.0, "bpm_b": 120.0, "offset_b": 0.25},
        {"name": "moderate_tempo_difference", "bpm_a": 128.0, "bpm_b": 120.0, "offset_b": 0.10},
        {"name": "large_tempo_difference", "bpm_a": 140.0, "bpm_b": 115.0, "offset_b": 0.0},
        {"name": "downbeat_phase_shift_bar", "bpm_a": 120.0, "bpm_b": 120.0, "offset_b": 1.0},
    ]

    results = []
    for sc in scenarios:
        _, beats_a, downbeats_a = create_synthetic_pulse_track(sc["bpm_a"], duration_s=10.0, offset_s=0.0)
        _, beats_b, downbeats_b = create_synthetic_pulse_track(sc["bpm_b"], duration_s=10.0, offset_s=sc["offset_b"])

        grid_a = build_beat_grid("track_a", 10.0, sc["bpm_a"], beats_a, 0.95, downbeats_a)
        grid_b = build_beat_grid("track_b", 10.0, sc["bpm_b"], beats_b, 0.95, downbeats_b)

        sync_res = compute_synchronization(grid_a, grid_b)

        results.append({
            "scenario": sc["name"],
            "bpm_a": sc["bpm_a"],
            "bpm_b": sc["bpm_b"],
            "status": sync_res.status.value,
            "stretch_ratio": sync_res.applied_stretch_ratio,
            "applied_offset_s": sync_res.applied_offset_seconds,
            "mae_ms": sync_res.metrics.mean_absolute_error_ms,
            "median_error_ms": sync_res.metrics.median_error_ms,
            "max_error_ms": sync_res.metrics.max_error_ms,
            "downbeat_error_ms": sync_res.metrics.downbeat_error_ms,
            "matched_beats": len(sync_res.beat_correspondences),
            "confidence": sync_res.confidence,
        })
    return results


def main():
    parser = argparse.ArgumentParser(description="Phase 3 Two-Track Synchronization Benchmark Harness")
    parser.add_argument("track_a", type=Path, nargs="?", help="Master audio track A")
    parser.add_argument("track_b", type=Path, nargs="?", help="Slave audio track B to synchronize")
    parser.add_argument("--anchor-bar-a", type=int, default=None, help="Target bar on track A to align downbeats")
    parser.add_argument("--tracker", type=str, default="beat_this", choices=["beat_this", "librosa"])
    parser.add_argument("--synthetic-suite", action="store_true", help="Run deterministic synthetic test suite")
    args = parser.parse_args()

    if args.synthetic_suite or (not args.track_a and not args.track_b):
        print("Running synthetic synchronization benchmark battery...\n")
        bench_results = run_synthetic_benchmark_suite()
        print(json.dumps(bench_results, indent=2))
        return

    if not args.track_a or not args.track_b:
        print("Error: Both track_a and track_b paths are required.")
        sys.exit(1)

    print(f"Synchronizing: Master='{args.track_a.name}' with Slave='{args.track_b.name}'...")
    result = synchronize_audio_files(
        path_a=args.track_a,
        path_b=args.track_b,
        anchor_bar_a=args.anchor_bar_a,
        tracker_name=args.tracker,
        render_preview=True,
    )

    print("\n--- Synchronization Result ---")
    print(json.dumps(result.model_dump(), indent=2))


if __name__ == "__main__":
    main()
